import mujoco
import mujoco.viewer
import numpy as np
import hydra
import cv2
import time
import sys
import os

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster
from sensor_msgs.msg import JointState
from sensor_msgs.msg import LaserScan


class MujocoRosNode(Node):
    def __init__(self, model, data):
        super().__init__("mujoco_ros_node")
        
        self.model = model
        self.data = data

        # Wheel parameters
        self.wheel_radius = 0.1      # wheel radius (m)
        self.wheel_base   = 0.531    # distance between wheels (m)

        # Wheel Actuator IDs
        self.left_wheel_id  = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "left_wheel_act")
        self.right_wheel_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "right_wheel_act")

        self.cmd_sub = self.create_subscription(Twist, "/cmd_vel", self.drive_callback, 10)
        self.pub_odom = self.create_publisher(Odometry, "/odom", 10)

        self.bridge = CvBridge()
        self.pub_img_head  = self.create_publisher(Image, "/head_cam/image", 10)
        self.pub_img_right = self.create_publisher(Image, "/right_hand_cam/image", 10)
        self.pub_img_left  = self.create_publisher(Image, "/left_hand_cam/image", 10)

        self.tf_br = TransformBroadcaster(self)

        self.base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.cam_head_id  = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "head_cam")
        self.cam_right_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "right_hand_cam")
        self.cam_left_id  = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "left_hand_cam")

        self.num_beams = 360
        self.min_angle = 0.0
        self.max_angle = 2 * np.pi
        self.inc_angle = (self.max_angle - self.min_angle) / self.num_beams
        self.lidar_min_range = 0.05
        self.lidar_max_range = 10.0

        self.lidar0_origin = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "lidar0_origin")
        self.lidar1_origin = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "lidar1_origin")

        self.pub_lidar0 = self.create_publisher(LaserScan, "/lidar0/scan", 10)
        self.pub_lidar1 = self.create_publisher(LaserScan, "/lidar1/scan", 10)

        self.lidar0_sites = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"lidar0_beam")
                             for i in range(360)]
        self.lidar1_sites = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"lidar1_beam")
                             for i in range(360)]

        self.lidar0_frame = "lidar0"
        self.lidar1_frame = "lidar1"

        self.pub_merged = self.create_publisher(LaserScan, "/scan", 10)

        # ── Joint command / state interface (VR teleop) ──
        self._joint_names = (
            [f"torso_{i}" for i in range(6)] +
            [f"right_arm_{i}" for i in range(7)] +
            [f"left_arm_{i}" for i in range(7)] +
            ["head_0", "head_1"] +
            ["right_gripper", "left_gripper"]
        )
        # joint name → qpos index
        self._jnt_qpos_idx = {}
        # gripper uses different MuJoCo joint names than our command names
        _qpos_joint_map = {
            "right_gripper": "gripper_finger_r2",
            "left_gripper": "gripper_finger_l1",
        }
        for jn in self._joint_names:
            mj_jn = _qpos_joint_map.get(jn, jn)
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, mj_jn)
            if jid != -1:
                self._jnt_qpos_idx[jn] = model.jnt_qposadr[jid]

        # joint name → actuator id
        _act_names = {
            **{f"torso_{i}": f"link{i+1}_act" for i in range(6)},
            **{f"right_arm_{i}": f"right_arm_{i+1}_act" for i in range(7)},
            **{f"left_arm_{i}": f"left_arm_{i+1}_act" for i in range(7)},
            "head_0": "head_0_act",
            "head_1": "head_1_act",
            "right_gripper": "right_finger_act",
            "left_gripper": "left_finger_act",
        }
        self._jnt_act_idx = {}
        for jn, aname in _act_names.items():
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
            if aid != -1:
                self._jnt_act_idx[jn] = aid

        # ── 팔 임피던스 제어 (중력보상 포함) ──
        # 실제 로봇: τ = gravity_comp + kp*(target - q) - kv*qdot
        self._imp_kp = 50.0       # stiffness  (실제 로봇 impedance_stiffness)
        self._imp_kv = 14.0       # damping    (≈ 2*sqrt(kp * I))
        self._imp_torque_limit = 30.0  # N·m

        self._arm_joint_names = (
            [f"right_arm_{i}" for i in range(7)] +
            [f"left_arm_{i}" for i in range(7)]
        )
        # arm joint → (actuator_id, qpos_idx, dof_idx) 캐시
        self._arm_imp_map = []
        for jn in self._arm_joint_names:
            aid = self._jnt_act_idx.get(jn)
            qidx = self._jnt_qpos_idx.get(jn)
            mj_jn = jn
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, mj_jn)
            didx = model.jnt_dofadr[jid] if jid != -1 else None
            if aid is not None and qidx is not None and didx is not None:
                self._arm_imp_map.append((jn, aid, qidx, didx))
        # arm target positions (초기값: 0, ready pose에서 덮어씀)
        self._arm_targets = {}

        self._joint_cmd_sub = self.create_subscription(
            JointState, "/joint_commands", self._joint_cmd_callback, 10)
        self._joint_state_pub = self.create_publisher(
            JointState, "/joint_states", 10)

        # EEF pose publisher
        from std_msgs.msg import Float32MultiArray
        self._eef_pub = self.create_publisher(
            Float32MultiArray, "/eef_poses", 10)
        self._ee_r_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "EE_BODY_R")
        self._ee_l_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "EE_BODY_L")
        self.get_logger().info("Joint command/state interface enabled")

    def compute_lidar_scan(self, site_id, num_beams=360, max_range=10.0):
        if num_beams is None:
            num_beams = self.num_beams
        if max_range is None:
            max_range = self.lidar_max_range

        ranges = []

        origin = self.data.site_xpos[site_id]  # (3,)
        R = self.data.site_xmat[site_id].reshape(3,3)

        geomgroup = np.ones(6, dtype=np.uint8)
        geomid = np.zeros(1, dtype=np.int32)

        RANGE_CUTOFF = 0.4

        for i in range(num_beams):
            angle = self.min_angle + i * self.inc_angle

            local_dir = np.array([np.cos(angle), np.sin(angle), 0.0])
            direction = R @ local_dir
            direction /= np.linalg.norm(direction)
    
            # cast ray
            dist = mujoco.mj_ray(
                self.model, self.data,
                origin, direction,
                geomgroup,
                1,
                -1,
                geomid
            )

            if dist > 0.0 and dist < RANGE_CUTOFF:
                ranges.append(max_range)
                continue

            if dist <= 0 or dist >= 1e6:
                ranges.append(max_range)
            else:
                ranges.append(min(dist, max_range))

        return ranges

    def publish_lidar_scan(self, ranges, stamp, lidar, frame_id):
        msg = LaserScan()
        msg.header.stamp = stamp
        msg.header.frame_id = frame_id

        msg.angle_min = self.min_angle
        msg.angle_max = self.max_angle
        msg.angle_increment = self.inc_angle

        msg.range_min = self.lidar_min_range
        msg.range_max = self.lidar_max_range
        msg.ranges = ranges

        lidar.publish(msg)

    def publish_merged_scan(self, r0, r1, stamp):
        N = self.num_beams
        angle_min = self.min_angle
        angle_inc = self.inc_angle
        max_range = self.lidar_max_range

        base_pos = self.data.xpos[self.base_id].copy()  # (3,)
        base_rot = self.data.xmat[self.base_id].reshape(3, 3)
        R_base_world = base_rot.T    

        merged_ranges = [max_range] * N

        def accumulate_from_lidar(site_id, ranges):
            origin = self.data.site_xpos[site_id].copy()
            R = self.data.site_xmat[site_id].reshape(3, 3)

            for i in range(N):
                r = ranges[i]
                if r <= 0.0 or r >= max_range:
                    continue

                angle_local = angle_min + i * angle_inc
                local_dir = np.array([np.cos(angle_local), np.sin(angle_local), 0.0])

                dir_world = R @ local_dir
                dir_world /= np.linalg.norm(dir_world)

                hit_world = origin + r * dir_world

                v_world = hit_world - base_pos
                v_base  = R_base_world @ v_world

                dist_base = np.linalg.norm(v_base[:2])
                if dist_base <= 0.0:
                    continue

                theta = np.arctan2(v_base[1], v_base[0])
                if theta < 0:
                    theta += 2 * np.pi

                j = int((theta - angle_min) / angle_inc)
                if j < 0 or j >= N:
                    continue

                if dist_base < merged_ranges[j]:
                    merged_ranges[j] = dist_base

        accumulate_from_lidar(self.lidar0_origin, r0)
        accumulate_from_lidar(self.lidar1_origin, r1)

        merged = LaserScan()
        merged.header.stamp = stamp
        merged.header.frame_id = "base_link"

        merged.angle_min = self.min_angle
        merged.angle_max = self.max_angle
        merged.angle_increment = self.inc_angle

        merged.range_min = 0.05
        merged.range_max = self.lidar_max_range
        merged.ranges = merged_ranges

        self.pub_merged.publish(merged)

    def publish_tf(self, stamp, parent, child, pos, quat):
        tf_msg = TransformStamped()

        tf_msg.header.stamp = stamp
        tf_msg.header.frame_id = parent
        tf_msg.child_frame_id = child

        tf_msg.transform.translation.x = float(pos[0])
        tf_msg.transform.translation.y = float(pos[1])
        tf_msg.transform.translation.z = float(pos[2])

        tf_msg.transform.rotation.w = float(quat[0])
        tf_msg.transform.rotation.x = float(quat[1])
        tf_msg.transform.rotation.y = float(quat[2])
        tf_msg.transform.rotation.z = float(quat[3])

        self.tf_br.sendTransform(tf_msg)

    def pub_odometry(self, stamp):
        msg = Odometry()
        msg.header.stamp = stamp
        msg.header.frame_id = "odom"
        msg.child_frame_id = "base_link"

        world_pos = self.data.xpos[self.base_id]
        world_quat = self.data.xquat[self.base_id]

        msg.pose.pose.position.x = world_pos[0]
        msg.pose.pose.position.y = world_pos[1]
        msg.pose.pose.position.z = world_pos[2]

        msg.pose.pose.orientation.w = world_quat[0]
        msg.pose.pose.orientation.x = world_quat[1]
        msg.pose.pose.orientation.y = world_quat[2]
        msg.pose.pose.orientation.z = world_quat[3]

        msg.twist.twist.linear.x = self.data.cvel[self.base_id][0]
        msg.twist.twist.linear.y = self.data.cvel[self.base_id][1]
        msg.twist.twist.linear.z = self.data.cvel[self.base_id][2]

        msg.twist.twist.angular.x = self.data.cvel[self.base_id][3]
        msg.twist.twist.angular.y = self.data.cvel[self.base_id][4]
        msg.twist.twist.angular.z = self.data.cvel[self.base_id][5]

        self.pub_odom.publish(msg)

    def pub_image(self, img, stamp, frame_id, pub):
        msg = self.bridge.cv2_to_imgmsg(img, encoding="bgr8")
        msg.header.stamp = stamp
        msg.header.frame_id = frame_id
        pub.publish(msg)

    def drive_callback(self, msg):
        v = msg.linear.x
        w = msg.angular.z

        wl = (v - w * self.wheel_base / 2.0) / self.wheel_radius
        wr = (v + w * self.wheel_base / 2.0) / self.wheel_radius

        self.data.ctrl[self.left_wheel_id]  = wl
        self.data.ctrl[self.right_wheel_id] = wr

    _ARM_SET = frozenset(
        [f"right_arm_{i}" for i in range(7)] +
        [f"left_arm_{i}" for i in range(7)]
    )

    def _joint_cmd_callback(self, msg):
        """Set actuator targets from /joint_commands.

        팔 관절은 target 위치만 저장 (토크는 compute_arm_impedance에서 계산).
        나머지(torso, head, gripper)는 기존처럼 data.ctrl에 직접 설정.
        """
        if msg.name:
            for name, pos in zip(msg.name, msg.position):
                if name in self._ARM_SET:
                    self._arm_targets[name] = pos
                else:
                    aid = self._jnt_act_idx.get(name)
                    if aid is not None:
                        self.data.ctrl[aid] = pos
        else:
            # No names — assume ordered torso(6)+right(7)+left(7)
            for i, jn in enumerate(self._joint_names):
                if i < len(msg.position):
                    if jn in self._ARM_SET:
                        self._arm_targets[jn] = msg.position[i]
                    else:
                        aid = self._jnt_act_idx.get(jn)
                        if aid is not None:
                            self.data.ctrl[aid] = msg.position[i]

    def compute_arm_impedance(self):
        """팔 관절 임피던스 토크 계산 (중력보상 포함).

        실제 로봇과 동일: τ = gravity_comp + kp*(target - q) - kv*qdot
        MuJoCo에서 qfrc_bias = Coriolis + gravity 이므로 그대로 사용.
        """
        for jn, aid, qidx, didx in self._arm_imp_map:
            target = self._arm_targets.get(jn)
            if target is None:
                # 아직 VR 명령이 없으면 현재 위치 유지
                target = self.data.qpos[qidx]
                self._arm_targets[jn] = target

            q = self.data.qpos[qidx]
            qdot = self.data.qvel[didx]
            gravity_comp = self.data.qfrc_bias[didx]

            tau = gravity_comp + self._imp_kp * (target - q) - self._imp_kv * qdot
            tau = max(-self._imp_torque_limit, min(self._imp_torque_limit, tau))
            self.data.ctrl[aid] = tau

    def pub_joint_states(self, stamp):
        """Publish current joint positions to /joint_states."""
        msg = JointState()
        msg.header.stamp = stamp
        msg.name = list(self._joint_names)
        positions = []
        for jn in self._joint_names:
            idx = self._jnt_qpos_idx.get(jn)
            if idx is not None:
                positions.append(float(self.data.qpos[idx]))
            else:
                positions.append(0.0)
        msg.position = positions
        self._joint_state_pub.publish(msg)

    def pub_eef_poses(self, stamp):
        """Publish EEF poses [rx,ry,rz,rR,rP,rY, lx,ly,lz,lR,lP,lY]."""
        from std_msgs.msg import Float32MultiArray
        vals = []
        for eid in (self._ee_r_id, self._ee_l_id):
            pos = self.data.xpos[eid]
            mat = self.data.xmat[eid].reshape(3, 3)
            # rotation matrix → roll, pitch, yaw
            sy = np.sqrt(mat[0, 0]**2 + mat[1, 0]**2)
            if sy > 1e-6:
                roll  = np.arctan2(mat[2, 1], mat[2, 2])
                pitch = np.arctan2(-mat[2, 0], sy)
                yaw   = np.arctan2(mat[1, 0], mat[0, 0])
            else:
                roll  = np.arctan2(-mat[1, 2], mat[1, 1])
                pitch = np.arctan2(-mat[2, 0], sy)
                yaw   = 0.0
            vals.extend([float(pos[0]), float(pos[1]), float(pos[2]),
                         float(roll), float(pitch), float(yaw)])
        msg = Float32MultiArray()
        msg.data = vals
        self._eef_pub.publish(msg)

    def mat2quat(self, mat):
        m = mat.reshape(3,3)
        qw = np.sqrt(1 + m[0,0] + m[1,1] + m[2,2]) / 2
        qx = (m[2,1] - m[1,2]) / (4*qw)
        qy = (m[0,2] - m[2,0]) / (4*qw)
        qz = (m[1,0] - m[0,1]) / (4*qw)
        return np.array([qw, qx, qy, qz])


# ═══════════════════════════════════════════════════════════
# Recording helpers  (--record 모드)
# ═══════════════════════════════════════════════════════════

# 관절 이름 (sim_recorder.py와 동일)
_REC_ARM_JOINTS = (
    [f"right_arm_{i}" for i in range(7)] +
    [f"left_arm_{i}" for i in range(7)]
)
_REC_GRIPPER_JOINTS = ["right_gripper", "left_gripper"]
_REC_STATE_JOINTS = _REC_ARM_JOINTS + _REC_GRIPPER_JOINTS  # 16


def _mat2rpy(mat):
    """3x3 rotation matrix → (roll, pitch, yaw)."""
    sy = np.sqrt(mat[0, 0]**2 + mat[1, 0]**2)
    if sy > 1e-6:
        roll  = np.arctan2(mat[2, 1], mat[2, 2])
        pitch = np.arctan2(-mat[2, 0], sy)
        yaw   = np.arctan2(mat[1, 0], mat[0, 0])
    else:
        roll  = np.arctan2(-mat[1, 2], mat[1, 1])
        pitch = np.arctan2(-mat[2, 0], sy)
        yaw   = 0.0
    return roll, pitch, yaw


def _setup_recording(cfg, ros_node):
    """녹화 컨텍스트 초기화. dict 반환."""
    # sim_recorder.py에서 LeRobotWriter, KeyboardController 임포트
    integration_dir = os.path.join(os.path.dirname(__file__), "..", "..", "integration")
    if integration_dir not in sys.path:
        sys.path.insert(0, os.path.abspath(integration_dir))
    from sim_recorder import LeRobotWriter, KeyboardController, ALL_CAMERA_KEYS, CAMERA_NAMES

    from datetime import datetime
    output_name = cfg.record.output or f"sim_rby1_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir = os.path.realpath(
        os.path.join(os.path.dirname(__file__), "..", "..", "data", output_name))

    cam_h = cfg.camera.head.height
    cam_w = cfg.camera.head.width

    from pathlib import Path
    writer = LeRobotWriter(
        root=Path(output_dir),
        fps=cfg.record.fps,
        task=cfg.record.task,
        use_camera=True,
        cam_height=cam_h,
        cam_width=cam_w,
    )

    kb = KeyboardController()
    kb.__enter__()

    rec = {
        "writer": writer,
        "kb": kb,
        "fps": cfg.record.fps,
        "max_episodes": cfg.record.episodes,
        "output_dir": output_dir,
        "cam_names": CAMERA_NAMES,
        "all_cam_keys": ALL_CAMERA_KEYS,
        # 상태
        "recording": False,
        "ep_idx": 0,
        "start_time": None,
        "last_sample_time": 0.0,
        "sample_interval": 1.0 / cfg.record.fps,
        "frame_count": 0,
        # 에피소드 버퍼
        "buf_states": [],
        "buf_actions": [],
        "buf_eef": [],
        "buf_images": {c: [] for c in ALL_CAMERA_KEYS},
        # 완료 플래그
        "done": False,
        # qpos/ctrl 인덱스 캐시
        "_qpos_idx": [ros_node._jnt_qpos_idx.get(jn) for jn in _REC_STATE_JOINTS],
        "_ctrl_idx": [ros_node._jnt_act_idx.get(jn) for jn in _REC_STATE_JOINTS],
        "_ee_r_id": ros_node._ee_r_id,
        "_ee_l_id": ros_node._ee_l_id,
    }

    print(f"\n{'='*60}")
    print(f"  녹화 모드 (MuJoCo 직접 캡처)")
    print(f"{'='*60}")
    print(f"  출력: {output_dir}")
    print(f"  태스크: {cfg.record.task}")
    print(f"  에피소드: {cfg.record.episodes}")
    print(f"  FPS: {cfg.record.fps}")
    print(f"  해상도: {cam_h}×{cam_w} + 224×224")
    print(f"{'='*60}")
    print(f"  SPACE  녹화 시작/일시정지")
    print(f"  ENTER  에피소드 저장 → 다음")
    print(f"  R      현재 에피소드 취소")
    print(f"  Q      종료")
    print(f"{'='*60}\n")

    return rec


def _get_state_from_mujoco(data, qpos_indices):
    """MuJoCo data.qpos에서 상태 벡터 추출 (16-dim)."""
    return np.array(
        [float(data.qpos[idx]) if idx is not None else 0.0
         for idx in qpos_indices],
        dtype=np.float32)


def _get_action_from_mujoco(data, ctrl_indices):
    """MuJoCo data.ctrl에서 액션 벡터 추출 (16-dim).
    그리퍼(인덱스 7, 15)는 토크→[0,1] 정규화 변환.
    R: close = (50 - torque) / 150,  L: close = (torque + 50) / 150
    """
    raw = np.array(
        [float(data.ctrl[idx]) if idx is not None else 0.0
         for idx in ctrl_indices],
        dtype=np.float32)
    # Right gripper (index 7)
    raw[7] = max(0.0, min(1.0, (50.0 - raw[7]) / 150.0))
    # Left gripper (index 15)
    raw[15] = max(0.0, min(1.0, (raw[15] + 50.0) / 150.0))
    return raw


def _get_eef_from_mujoco(data, ee_r_id, ee_l_id):
    """MuJoCo body xpos/xmat에서 EEF pose 추출 (12-dim)."""
    vals = []
    for eid in (ee_r_id, ee_l_id):
        pos = data.xpos[eid]
        mat = data.xmat[eid].reshape(3, 3)
        r, p, y = _mat2rpy(mat)
        vals.extend([float(pos[0]), float(pos[1]), float(pos[2]),
                     float(r), float(p), float(y)])
    return np.array(vals, dtype=np.float32)


def _make_224(img_rgb):
    """640×480 RGB → 224×224 center crop + resize."""
    h, w = img_rgb.shape[:2]
    crop = min(h, w)
    y0 = (h - crop) // 2
    x0 = (w - crop) // 2
    cropped = img_rgb[y0:y0+crop, x0:x0+crop]
    return cv2.resize(cropped, (224, 224), interpolation=cv2.INTER_AREA)


def _record_tick(rec, ros_node, data, head_rgb, right_rgb, left_rgb):
    """매 시뮬레이션 프레임에서 호출. 키보드 + 샘플링 처리."""
    if rec["done"]:
        return

    # 키보드 입력 (non-blocking)
    key = rec["kb"].get_key(timeout=0)

    if key:
        if key == ' ':
            rec["recording"] = not rec["recording"]
            if rec["recording"]:
                rec["start_time"] = rec["start_time"] or time.time()
                print("▶ 녹화")
            else:
                print("⏸ 일시정지")

        elif key in ('\n', '\r'):
            if rec["buf_states"]:
                n = len(rec["buf_states"])
                rec["writer"].add_episode(
                    rec["buf_states"], rec["buf_actions"],
                    rec["buf_eef"], rec["buf_images"], rec["ep_idx"])
                rec["ep_idx"] += 1
                print(f"✓ 에피소드 {rec['ep_idx']} 저장 ({n} 프레임)")
                _reset_episode_buf(rec)
                if rec["ep_idx"] >= rec["max_episodes"]:
                    print("모든 에피소드 완료")
                    rec["done"] = True
                else:
                    print(f"--- 에피소드 {rec['ep_idx'] + 1}/{rec['max_episodes']} ---")
            else:
                print("⚠ 프레임 없음")

        elif key.lower() == 'r':
            if rec["buf_states"]:
                _reset_episode_buf(rec)
                print("✗ 취소. 다시 녹화.")
            else:
                print("취소할 것 없음")

        elif key.lower() == 'q':
            if rec["buf_states"]:
                rec["writer"].add_episode(
                    rec["buf_states"], rec["buf_actions"],
                    rec["buf_eef"], rec["buf_images"], rec["ep_idx"])
                rec["ep_idx"] += 1
            rec["done"] = True
            print("녹화 종료")
            return

    # 녹화 중 샘플링
    if not rec["recording"]:
        return

    now = time.time()
    if now - rec["last_sample_time"] < rec["sample_interval"]:
        return
    rec["last_sample_time"] = now

    elapsed = now - rec["start_time"]
    if elapsed >= 300:  # MAX_EPISODE_DURATION 5분
        print("⏱ 최대 시간")
        rec["recording"] = False
        return

    # State / Action / EEF — MuJoCo에서 직접 읽기
    state = _get_state_from_mujoco(data, rec["_qpos_idx"])
    action = _get_action_from_mujoco(data, rec["_ctrl_idx"])
    eef = _get_eef_from_mujoco(data, rec["_ee_r_id"], rec["_ee_l_id"])

    rec["buf_states"].append(state)
    rec["buf_actions"].append(action)
    rec["buf_eef"].append(eef)

    # 이미지 — 이미 렌더링된 RGB, 프레임 드롭 없음
    cam_map = {
        "head_cam": head_rgb,
        "right_hand_cam": right_rgb,
        "left_hand_cam": left_rgb,
    }
    for cam_name, rgb in cam_map.items():
        rec["buf_images"][cam_name].append(rgb.copy())
        rec["buf_images"][f"{cam_name}_224"].append(_make_224(rgb))

    rec["frame_count"] += 1
    n = rec["frame_count"]
    if n % (rec["fps"] * 5) == 0:
        print(f"  [{n} 프레임, {elapsed:.1f}초]")


def _reset_episode_buf(rec):
    """에피소드 버퍼 초기화."""
    rec["buf_states"] = []
    rec["buf_actions"] = []
    rec["buf_eef"] = []
    rec["buf_images"] = {c: [] for c in rec["all_cam_keys"]}
    rec["start_time"] = None
    rec["recording"] = False
    rec["frame_count"] = 0


def _finalize_recording(rec):
    """녹화 정리: 파일 저장 + 키보드 복원."""
    if rec["ep_idx"] > 0:
        print("데이터셋 저장 중 (parquet + video)...")
        rec["writer"].finalize()
        print(f"\n{'='*60}")
        print(f"녹화 완료: {rec['output_dir']}  ({rec['ep_idx']} 에피소드)")
        print(f"{'='*60}")
    else:
        print("저장된 에피소드 없음")

    rec["kb"].__exit__(None, None, None)

@hydra.main(config_path="../config", config_name="cfg_rby1_base", version_base=None)
def main(cfg):
    rclpy.init()

    model = mujoco.MjModel.from_xml_path(cfg.scene_path)
    data = mujoco.MjData(model)

    ros_node = MujocoRosNode(model, data)

    # Spawn the robot
    data.qpos[:3] = cfg.robot.spawn.xyz
    data.qpos[3:7] = cfg.robot.spawn.quat

    # Set initial joint pose to ready pose
    import math
    _ready_pose = {
        **{f"torso_{i}": v for i, v in enumerate([0, 45, -90, 45, 0, 0])},
        **{f"right_arm_{i}": v for i, v in enumerate([0, -15, 0, -120, 0, 70, 0])},
        **{f"left_arm_{i}": v for i, v in enumerate([0, 15, 0, -120, 0, 70, 0])},
        "head_0": 0,    # pan  (좌우)
        "head_1": 45,   # tilt (아래 45°)
    }
    for jn, deg in _ready_pose.items():
        idx = ros_node._jnt_qpos_idx.get(jn)
        if idx is not None:
            data.qpos[idx] = math.radians(deg)
        # arm 관절은 임피던스 target으로 설정, 나머지는 ctrl로
        if jn in ros_node._ARM_SET:
            ros_node._arm_targets[jn] = math.radians(deg)
        else:
            aid = ros_node._jnt_act_idx.get(jn)
            if aid is not None:
                data.ctrl[aid] = math.radians(deg)

    mujoco.mj_forward(model, data)
    # 초기 임피던스 토크 계산 (중력보상)
    ros_node.compute_arm_impedance()

    renderer_head  = mujoco.Renderer(model, cfg.camera.head.height, cfg.camera.head.width)
    renderer_right = mujoco.Renderer(model, cfg.camera.right_hand.height, cfg.camera.right_hand.width)
    renderer_left  = mujoco.Renderer(model, cfg.camera.left_hand.height, cfg.camera.left_hand.width)

    # ── Recording setup ──
    record_enabled = cfg.record.enabled
    rec = None
    if record_enabled:
        rec = _setup_recording(cfg, ros_node)

    # Simulation Viewer
    with mujoco.viewer.launch_passive(model, data) as viewer:
        # Set initial camera to face robot & table
        spawn = cfg.robot.spawn.xyz
        viewer.cam.lookat[:] = [spawn[0] - 0.4, spawn[1], 0.9]
        viewer.cam.azimuth = 180
        viewer.cam.elevation = -20
        viewer.cam.distance = 3.0

        scan_time = 0.0
        scan_interval = 0.05 # 20Hz

        ee_r_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "EE_BODY_R")
        ee_l_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "EE_BODY_L")

        traj_r = []
        traj_l = []

        step_counter = 0
        SAMPLE_RATE = 7
        MAX_POINTS  = 500

        while viewer.is_running():
            # Process ROS2 callbacks (subscriptions)
            rclpy.spin_once(ros_node, timeout_sec=0)

            # 팔 임피던스 토크 계산 (중력보상 + PD)
            ros_node.compute_arm_impedance()

            mujoco.mj_step(model, data)

            with viewer.lock():
                p_r = data.xpos[ee_r_id].copy()
                p_l = data.xpos[ee_l_id].copy()

                step_counter += 1
                if step_counter % SAMPLE_RATE == 0:
                    traj_r.append(p_r)
                    traj_l.append(p_l)
                    traj_r = traj_r[-MAX_POINTS:]
                    traj_l = traj_l[-MAX_POINTS:]

                scn = viewer.user_scn
                i = 0 

                for p in traj_r:
                    mujoco.mjv_initGeom(
                        scn.geoms[i],
                        type=mujoco.mjtGeom.mjGEOM_SPHERE,
                        size=[0.01, 0.01, 0.01],
                        pos=p,
                        mat=np.eye(3).flatten(),
                        rgba=[0.0, 1.0, 1.0, 1.0],
                    )
                    i += 1

                for p in traj_l:
                    mujoco.mjv_initGeom(
                        scn.geoms[i],
                        type=mujoco.mjtGeom.mjGEOM_SPHERE,
                        size=[0.01, 0.01, 0.01],
                        pos=p,
                        mat=np.eye(3).flatten(),
                        rgba=[1.0, 0.0, 1.0, 1.0],
                    )
                    i += 1

                scn.ngeom = i

            viewer.sync()
            stamp = ros_node.get_clock().now().to_msg()

            ros_node.publish_tf(stamp, "odom", "base_link",
                                ros_node.data.xpos[ros_node.base_id],
                                ros_node.data.xquat[ros_node.base_id])
            for child, cid in [
                ("head_cam", ros_node.cam_head_id),
                ("right_hand_cam", ros_node.cam_right_id),
                ("left_hand_cam", ros_node.cam_left_id)
            ]:
                world_cam_pos = ros_node.data.cam_xpos[cid]
                world_cam_rot = ros_node.data.cam_xmat[cid].reshape(3,3)

                world_base_pos = ros_node.data.xpos[ros_node.base_id]
                world_base_rot = ros_node.data.xmat[ros_node.base_id].reshape(3,3)

                R_base_world = world_base_rot.T

                pos_local = R_base_world @ (world_cam_pos - world_base_pos)
                R_base_cam = R_base_world @ world_cam_rot

                quat_local = ros_node.mat2quat(R_base_cam)

                ros_node.publish_tf(stamp, "base_link", child, pos_local, quat_local)

            for child, sid in [
                (ros_node.lidar0_frame, ros_node.lidar0_origin),
                (ros_node.lidar1_frame, ros_node.lidar1_origin)
            ]:
                world_lidar_pos = ros_node.data.site_xpos[sid]
                world_lidar_rot = ros_node.data.site_xmat[sid].reshape(3,3)

                world_base_pos = ros_node.data.xpos[ros_node.base_id]
                world_base_rot = ros_node.data.xmat[ros_node.base_id].reshape(3,3)

                R_base_world = world_base_rot.T

                pos_local = R_base_world @ (world_lidar_pos - world_base_pos)
                R_base_lidar = world_lidar_rot @ R_base_world
                quat_local = ros_node.mat2quat(R_base_lidar)

                ros_node.publish_tf(stamp, "base_link", child, pos_local, quat_local)

            ros_node.pub_odometry(stamp)
            ros_node.pub_joint_states(stamp)
            ros_node.pub_eef_poses(stamp)

            renderer_head.update_scene(data, camera=cfg.camera.head.name)
            raw_head = renderer_head.render()
            head_rgb = cv2.flip(raw_head, -1)
            img_head = cv2.cvtColor(head_rgb, cv2.COLOR_RGB2BGR)
            ros_node.pub_image(img_head, stamp, "head_cam", ros_node.pub_img_head)

            renderer_right.update_scene(data, camera=cfg.camera.right_hand.name)
            raw_right = renderer_right.render()
            right_rgb = raw_right.copy()
            img_right = cv2.cvtColor(right_rgb, cv2.COLOR_RGB2BGR)
            ros_node.pub_image(img_right, stamp, "right_hand_cam", ros_node.pub_img_right)

            renderer_left.update_scene(data, camera=cfg.camera.left_hand.name)
            raw_left = renderer_left.render()
            left_rgb = raw_left.copy()
            img_left = cv2.cvtColor(raw_left, cv2.COLOR_RGB2BGR)
            ros_node.pub_image(img_left, stamp, "left_hand_cam", ros_node.pub_img_left)

            # ── Recording: capture frames directly from MuJoCo ──
            if rec is not None:
                _record_tick(rec, ros_node, data, head_rgb, right_rgb, left_rgb)

            now = ros_node.get_clock().now().nanoseconds * 1e-9
            if now - scan_time >= scan_interval:
                scan_time = now

                ranges0 = ros_node.compute_lidar_scan(ros_node.lidar0_origin)
                ranges1 = ros_node.compute_lidar_scan(ros_node.lidar1_origin)

                ros_node.publish_lidar_scan(ranges0, stamp, ros_node.pub_lidar0, ros_node.lidar0_frame)
                ros_node.publish_lidar_scan(ranges1, stamp, ros_node.pub_lidar1, ros_node.lidar1_frame)

                ros_node.publish_merged_scan(ranges0, ranges1, stamp)

    if rec is not None:
        _finalize_recording(rec)

    ros_node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()