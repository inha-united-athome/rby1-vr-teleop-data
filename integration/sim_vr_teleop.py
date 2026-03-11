#!/usr/bin/env python3
"""
시뮬레이션 VR 원격조작 브리지.

실물 로봇 없이 Meta Quest VR → Isaac Sim(ROS2) 또는 MuJoCo(ROS2)로
원격조작을 수행하는 독립 스크립트.

동작 방식:
  1. Meta Quest에서 UDP로 컨트롤러 데이터 수신
  2. VR 컨트롤러 상대 운동 → 로봇 EE 목표 포즈 계산
  3. MoveIt2 IK (또는 자코비안 IK) → 관절 위치 계산
  4. ROS2 /joint_commands 토픽으로 관절 명령 발행
  5. ZMQ PUB으로 VRControlState 발행 (데이터 수집용)

사용법:
  python3 sim_vr_teleop.py \
      --local_ip 192.168.0.100 \
      --meta_quest_ip 192.168.0.50

  # Meta Quest 없이 테스트 (키보드/더미 모드):
  python3 sim_vr_teleop.py --dummy
"""

import argparse
import logging
import os
import signal
import time
import threading
import json
import pickle
import socket as net_socket

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)-8s - %(message)s"
)


def _get_local_ip() -> str:
    """로컬 네트워크 IP 자동 감지."""
    try:
        with net_socket.socket(net_socket.AF_INET, net_socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "0.0.0.0"

# ── VR↔Robot 좌표 변환 행렬 ───────────────────────────
T_conv = np.array([
    [0, -1, 0, 0],
    [0,  0, 1, 0],
    [1,  0, 0, 0],
    [0,  0, 0, 1],
])


# ── RBY1-A 관절 배치 ─────────────────────────────────
JOINT_NAMES = (
    [f"torso_{i}" for i in range(6)] +
    [f"right_arm_{i}" for i in range(7)] +
    [f"left_arm_{i}" for i in range(7)] +
    [f"head_{i}" for i in range(2)] +
    ["right_gripper", "left_gripper"]
)

TORSO_SLICE = slice(0, 6)
RIGHT_ARM_SLICE = slice(6, 13)
LEFT_ARM_SLICE = slice(13, 20)
HEAD_SLICE = slice(20, 22)
GRIPPER_SLICE = slice(22, 24)

READY_POSE = np.concatenate([
    np.deg2rad(
        [0.0, 45.0, -90.0, 45.0, 0.0, 0.0] +  # torso
        [0.0, -15.0, 0.0, -120.0, 0.0, 70.0, 0.0] +  # right arm
        [0.0, 15.0, 0.0, -120.0, 0.0, 70.0, 0.0] +  # left arm
        [0.0, 45.0]  # head (pan=0, tilt=45° down)
    ),
    [0.0, 0.0],  # gripper (open torque: right=+50, left=-50, handled in _send_joint_commands)
])


class SimVRState:
    """시뮬레이션 VR 텔레오퍼레이션 상태."""
    def __init__(self):
        self.controller_state = {}
        self.joint_positions = np.zeros(24)  # 현재 관절 위치 (ROS2에서 수신, 그리퍼 포함)

        # 클러칭 상태
        self.is_right_following = False
        self.is_left_following = False
        self.is_torso_following = False

        # 컨트롤러 포즈
        self.right_controller_start = np.eye(4)
        self.right_controller_current = np.eye(4)
        self.left_controller_start = np.eye(4)
        self.left_controller_current = np.eye(4)
        self.head_controller_start = np.eye(4)
        self.head_controller_current = np.eye(4)

        # EE 포즈 (FK에서 계산)
        self.right_ee_start = np.eye(4)
        self.right_ee_current = np.eye(4)
        self.left_ee_start = np.eye(4)
        self.left_ee_current = np.eye(4)
        self.torso_start = np.eye(4)
        self.torso_current = np.eye(4)

        # 잠금 포즈 (클러칭 해제 시 유지)
        self.right_locked = np.eye(4)
        self.left_locked = np.eye(4)
        self.torso_locked = np.eye(4)

        # 모바일 베이스
        self.linear_velocity = np.zeros(2)
        self.angular_velocity = 0.0

        # 그리퍼
        self.right_gripper = 0.0
        self.left_gripper = 0.0

        # 토르소/헤드 목표 관절 위치 (고정 유지 — 현재 값이 아닌 목표값)
        self.desired_torso_q = READY_POSE[TORSO_SLICE].copy()
        self.desired_head_q = READY_POSE[HEAD_SLICE].copy()

        # 상태 플래그
        self.is_initialized = False
        self.is_stopped = False
        self.event_right_a = False
        self.event_left_y = False


class SimVRTeleop:
    """시뮬레이션 VR 텔레오퍼레이션 메인 클래스."""

    def __init__(self, args):
        self.args = args
        self.state = SimVRState()
        self.dt = 0.1  # 10Hz 제어 루프
        self._running = False

        # ROS2 노드
        self.ros_node = None
        self._joint_cmd_pub = None
        self._cmd_vel_pub = None
        self._gripper_pubs = {}

        # ZMQ
        self.zmq_socket = None

        # FK 계산을 위한 MuJoCo model (오프라인)
        self.mj_model = None
        self.mj_data = None

    # ── 초기화 ────────────────────────────────────────

    def setup(self):
        """ROS2 + ZMQ + (선택) UDP 초기화."""
        self._setup_dynamics()
        self._setup_ros2()
        self._setup_zmq()

        if not self.args.dummy:
            self._setup_vr_udp()
        else:
            logging.info("Dummy mode — VR 입력 없이 실행")

    def _setup_ros2(self):
        """ROS2 노드 및 토픽 설정."""
        try:
            import rclpy
            from rclpy.node import Node
            from sensor_msgs.msg import JointState
            from geometry_msgs.msg import Twist
            from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
            from builtin_interfaces.msg import Duration

            try:
                rclpy.init()
            except RuntimeError:
                # 이미 init된 경우
                pass

            self.ros_node = rclpy.create_node("sim_vr_teleop")
            self._rclpy = rclpy
            self._JointState = JointState
            self._Twist = Twist
            self._JointTrajectory = JointTrajectory
            self._JointTrajectoryPoint = JointTrajectoryPoint
            self._Duration = Duration

            # 관절 상태 구독 (시뮬레이션에서 수신)
            self.ros_node.create_subscription(
                JointState, "/joint_states",
                self._joint_state_cb, 10)

            # 관절 명령 발행
            self._joint_cmd_pub = self.ros_node.create_publisher(
                JointState, "/joint_commands", 10)

            # 모바일 베이스
            self._cmd_vel_pub = self.ros_node.create_publisher(
                Twist, "/cmd_vel", 10)

            # 개별 컨트롤러 경로 — JointTrajectory 기반
            for ctrl_name in ["rby1_right_arm_controller",
                              "rby1_left_arm_controller",
                              "rby1_torso_controller",
                              "rby1_head_controller"]:
                topic = f"/{ctrl_name}/joint_trajectory"
                self._gripper_pubs[ctrl_name] = self.ros_node.create_publisher(
                    JointTrajectory, topic, 10)

            # 스핀은 메인 루프에서 spin_once로 처리
            self._rclpy = rclpy

            logging.info("[ROS2] Node 'sim_vr_teleop' started")
        except ImportError:
            logging.warning("[ROS2] rclpy 미설치 — ROS2 비활성")

    def _setup_zmq(self):
        """ZMQ PUB 소켓 — 외부 구독자(데이터 수집)용."""
        try:
            import zmq
            ctx = zmq.Context()
            self.zmq_socket = ctx.socket(zmq.PUB)
            self.zmq_socket.bind(self.args.server)
            logging.info(f"[ZMQ] PUB bound to {self.args.server}")
        except ImportError:
            logging.warning("[ZMQ] pyzmq 미설치 — ZMQ 비활성")

    def _setup_dynamics(self):
        """MuJoCo 모델 로드 (오프라인 FK/자코비안 계산용)."""
        try:
            model_dir = os.path.join(
                os.path.dirname(__file__), "..",
                "rby1-mujoco-ros2", "models", "mujoco")
            model_path = os.path.join(model_dir, "model_act.xml")
            if not os.path.isfile(model_path):
                raise FileNotFoundError(f"MuJoCo model not found: {model_path}")

            # MuJoCo는 include 경로를 XML 기준으로 해석하므로 cwd 변경
            prev_cwd = os.getcwd()
            os.chdir(model_dir)
            self.mj_model = mujoco.MjModel.from_xml_path("model_act.xml")
            os.chdir(prev_cwd)
            self.mj_data = mujoco.MjData(self.mj_model)

            # Body IDs for EE
            self._ee_body_r = mujoco.mj_name2id(
                self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "EE_BODY_R")
            self._ee_body_l = mujoco.mj_name2id(
                self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "EE_BODY_L")
            self._torso_body = mujoco.mj_name2id(
                self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "link_torso_5")

            # Joint qpos addresses for our controlled joints
            self._qpos_adr = {}
            self._dof_adr = {}
            for jn in JOINT_NAMES:
                jid = mujoco.mj_name2id(
                    self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, jn)
                if jid >= 0:
                    self._qpos_adr[jn] = self.mj_model.jnt_qposadr[jid]
                    self._dof_adr[jn] = self.mj_model.jnt_dofadr[jid]

            # Right arm DOF indices into nv (for Jacobian column extraction)
            self._right_arm_dofs = [
                self._dof_adr[f"right_arm_{i}"] for i in range(7)]
            self._left_arm_dofs = [
                self._dof_adr[f"left_arm_{i}"] for i in range(7)]

            logging.info(
                f"[Dynamics] MuJoCo model loaded: "
                f"nq={self.mj_model.nq}, nv={self.mj_model.nv}, "
                f"EE_R={self._ee_body_r}, EE_L={self._ee_body_l}")
        except Exception as e:
            logging.error(f"[Dynamics] MuJoCo 모델 로드 실패: {e}")
            self.mj_model = None
            self.mj_data = None

    def _setup_vr_udp(self):
        """Meta Quest → UDP 수신 스레드."""
        local_ip = self.args.local_ip
        local_port = 5005
        quest_ip = self.args.meta_quest_ip
        quest_port = 6000

        # Meta Quest에 PC 주소 알림
        try:
            with net_socket.socket(net_socket.AF_INET, net_socket.SOCK_DGRAM) as sock:
                msg = json.dumps({"ip": local_ip, "port": local_port}).encode()
                sock.sendto(msg, (quest_ip, quest_port))
                logging.info(f"[UDP] Sent PC info to Quest: {local_ip}:{local_port}")
        except Exception as e:
            logging.error(f"[UDP] Failed to notify Quest: {e}")

        def udp_recv():
            with net_socket.socket(net_socket.AF_INET, net_socket.SOCK_DGRAM) as s:
                s.bind((local_ip, local_port))
                logging.info(f"[UDP] Listening on {local_ip}:{local_port}")
                while self._running:
                    try:
                        data, _ = s.recvfrom(4096)
                        self.state.controller_state = json.loads(data.decode())
                    except Exception:
                        pass

        t = threading.Thread(target=udp_recv, daemon=True)
        t.start()

    # ── ROS2 콜백 ─────────────────────────────────────

    def _joint_state_cb(self, msg):
        """시뮬레이터에서 관절 상태 수신."""
        if msg.position:
            pos = np.array(msg.position)
            # 이름 기반 매핑
            name_map = {n: i for i, n in enumerate(msg.name)}
            for i, jn in enumerate(JOINT_NAMES):
                if jn in name_map:
                    self.state.joint_positions[i] = pos[name_map[jn]]

    # ── FK 계산 ───────────────────────────────────────

    def _sync_mj_state(self):
        """현재 joint_positions를 MuJoCo data에 동기화."""
        for i, jn in enumerate(JOINT_NAMES):
            adr = self._qpos_adr.get(jn)
            if adr is not None:
                self.mj_data.qpos[adr] = self.state.joint_positions[i]
        mujoco.mj_forward(self.mj_model, self.mj_data)

    def _compute_fk(self):
        """현재 관절 상태에서 EE 포즈 계산."""
        if self.mj_model is None:
            return

        self._sync_mj_state()

        # EE_BODY_R
        pos_r = self.mj_data.xpos[self._ee_body_r].copy()
        mat_r = self.mj_data.xmat[self._ee_body_r].reshape(3, 3).copy()
        self.state.right_ee_current = np.eye(4)
        self.state.right_ee_current[:3, :3] = mat_r
        self.state.right_ee_current[:3, 3] = pos_r

        # EE_BODY_L
        pos_l = self.mj_data.xpos[self._ee_body_l].copy()
        mat_l = self.mj_data.xmat[self._ee_body_l].reshape(3, 3).copy()
        self.state.left_ee_current = np.eye(4)
        self.state.left_ee_current[:3, :3] = mat_l
        self.state.left_ee_current[:3, 3] = pos_l

        # Torso
        pos_t = self.mj_data.xpos[self._torso_body].copy()
        mat_t = self.mj_data.xmat[self._torso_body].reshape(3, 3).copy()
        self.state.torso_current = np.eye(4)
        self.state.torso_current[:3, :3] = mat_t
        self.state.torso_current[:3, 3] = pos_t

    # ── 자코비안 기반 수치 IK ─────────────────────────

    def _jacobian_ik(self, target_se3: np.ndarray, arm: str,
                     current_q: np.ndarray, max_iter: int = 50,
                     tol: float = 1e-3, damping: float = 0.05) -> np.ndarray:
        """
        MuJoCo mj_jacBody 기반 Damped Least Squares IK.
        target_se3: 4x4 목표 SE(3)
        arm: 'right' 또는 'left'
        current_q: 현재 관절 위치 (7,)
        """
        if self.mj_model is None:
            return current_q

        body_id = self._ee_body_r if arm == "right" else self._ee_body_l
        dof_ids = self._right_arm_dofs if arm == "right" else self._left_arm_dofs
        arm_slice = RIGHT_ARM_SLICE if arm == "right" else LEFT_ARM_SLICE

        # 작업용 MuJoCo data 복사 (원본 보존)
        q_work = self.state.joint_positions.copy()

        nv = self.mj_model.nv
        jacp = np.zeros((3, nv))
        jacr = np.zeros((3, nv))

        for _ in range(max_iter):
            # qpos에 현재 작업 값 설정
            for i, jn in enumerate(JOINT_NAMES):
                adr = self._qpos_adr.get(jn)
                if adr is not None:
                    self.mj_data.qpos[adr] = q_work[i]
            mujoco.mj_forward(self.mj_model, self.mj_data)

            # 현재 EE 포즈
            cur_pos = self.mj_data.xpos[body_id].copy()
            cur_mat = self.mj_data.xmat[body_id].reshape(3, 3).copy()

            # 위치 오차
            pos_err = target_se3[:3, 3] - cur_pos

            # 방향 오차 (로그 맵)
            R_err = target_se3[:3, :3] @ cur_mat.T
            rot_err = R.from_matrix(R_err).as_rotvec()

            err = np.concatenate([pos_err, rot_err])
            if np.linalg.norm(err) < tol:
                break

            # MuJoCo 자코비안 (전체 nv 열)
            mujoco.mj_jacBody(self.mj_model, self.mj_data, jacp, jacr, body_id)

            # 해당 팔 관절 열만 추출 → (6, 7)
            J = np.vstack([
                jacp[:, dof_ids],
                jacr[:, dof_ids],
            ])

            # Damped Least Squares: dq = J^T (J J^T + λ²I)^{-1} e
            JJt = J @ J.T + (damping ** 2) * np.eye(6)
            dq = J.T @ np.linalg.solve(JJt, err)

            q_work[arm_slice] += dq

        return q_work[arm_slice]

    # ── VR 입력 처리 ──────────────────────────────────

    def _process_vr_input(self):
        """VR 컨트롤러 데이터 → 클러칭 + EE 목표 계산."""
        cs = self.state.controller_state
        if not cs or "hands" not in cs:
            return

        hands = cs["hands"]

        # ── 오른팔 ──
        if "right" in hands:
            rc = hands["right"]
            self.state.right_controller_current = T_conv.T @ _pose_to_se3(
                rc["position"], rc["rotation"]) @ T_conv

            grip = rc["buttons"]["grip"] > 0.8
            if self.state.is_right_following and not grip:
                self.state.is_right_following = False
            if not self.state.is_right_following and grip:
                self.state.right_controller_start = self.state.right_controller_current.copy()
                self.state.right_ee_start = self.state.right_ee_current.copy()
                self.state.is_right_following = True

            # 그리퍼
            self.state.right_gripper = rc["buttons"]["trigger"]

            # 모바일 베이스 (오른쪽 썸스틱 → 직접 속도)
            ts = rc["buttons"]["thumbstickAxis"]
            self.state.linear_velocity = 0.5 * np.array([ts[1], ts[0]])

            # A 버튼 → 레디 포즈
            if rc["buttons"].get("primaryButton", False):
                self.state.event_right_a = True

        # ── 왼팔 ──
        if "left" in hands:
            lc = hands["left"]
            self.state.left_controller_current = T_conv.T @ _pose_to_se3(
                lc["position"], lc["rotation"]) @ T_conv

            grip = lc["buttons"]["grip"] > 0.8
            if self.state.is_left_following and not grip:
                self.state.is_left_following = False
            if not self.state.is_left_following and grip:
                self.state.left_controller_start = self.state.left_controller_current.copy()
                self.state.left_ee_start = self.state.left_ee_current.copy()
                self.state.is_left_following = True

            self.state.left_gripper = 1.0 - lc["buttons"]["trigger"]

            # 모바일 베이스 (왼쪽 썸스틱 → 회전)
            ts = lc["buttons"]["thumbstickAxis"]
            self.state.angular_velocity = 1.0 * ts[0]

            # Y 버튼 → 토르소 제로 포즈
            if lc["buttons"].get("secondaryButton", False):
                self.state.event_left_y = True

    def _compute_ee_targets(self):
        """클러칭 상태로 EE 목표 포즈 계산."""
        T_rot = np.eye(4)
        T_rot[:3, :3] = R.from_euler('y', 90, degrees=True).as_matrix()

        if self.state.is_right_following:
            diff = np.linalg.inv(self.state.right_controller_start) @ \
                   self.state.right_controller_current
            diff_global = T_rot @ diff @ T_rot.T
            right_target = self.state.right_ee_start @ diff_global
            self.state.right_locked = right_target
        else:
            right_target = self.state.right_locked

        if self.state.is_left_following:
            diff = np.linalg.inv(self.state.left_controller_start) @ \
                   self.state.left_controller_current
            diff_global = T_rot @ diff @ T_rot.T
            left_target = self.state.left_ee_start @ diff_global
            self.state.left_locked = left_target
        else:
            left_target = self.state.left_locked

        return right_target, left_target

    # ── ROS2 명령 발행 ────────────────────────────────

    def _send_joint_commands(self, right_q: np.ndarray, left_q: np.ndarray):
        """ROS2 /joint_commands로 관절 목표 발행."""
        if self._joint_cmd_pub is None:
            return

        msg = self._JointState()
        msg.name = list(JOINT_NAMES)

        # 전체 관절 위치 구성
        # 토르소/헤드는 목표값 고정 (현재 sim 위치를 되돌리면 복원력=0 → 중력으로 넘어짐)
        full_q = self.state.joint_positions.copy()
        full_q[TORSO_SLICE] = self.state.desired_torso_q
        full_q[RIGHT_ARM_SLICE] = right_q
        full_q[LEFT_ARM_SLICE] = left_q
        full_q[HEAD_SLICE] = self.state.desired_head_q
        # 그리퍼: VR trigger 0~1 → motor torque
        # right_finger_act: ctrl>0 → open (0.05), ctrl<0 → close (0)
        # left_finger_act:  ctrl<0 → open (-0.05), ctrl>0 → close (0)
        # trigger=0(open) → 열림 토크, trigger=1(close) → 닫힘 토크
        right_close = self.state.right_gripper   # 1=close, 0=open
        left_close = 1.0 - self.state.left_gripper  # invert back: 1=close, 0=open
        full_q[GRIPPER_SLICE] = np.array([
            50.0 - 150.0 * right_close,  # open=+50, close=-100
            -50.0 + 150.0 * left_close,  # open=-50, close=+100
        ])

        msg.position = full_q.tolist()
        self._joint_cmd_pub.publish(msg)

    def _send_ready_pose(self):
        """레디 포즈로 이동."""
        if self._joint_cmd_pub is None:
            return

        msg = self._JointState()
        msg.name = list(JOINT_NAMES)
        pose = READY_POSE.copy()
        pose[GRIPPER_SLICE] = [50.0, -50.0]  # open torque
        msg.position = pose.tolist()
        self._joint_cmd_pub.publish(msg)

        # 토르소/헤드 목표값 갱신
        self.state.desired_torso_q = READY_POSE[TORSO_SLICE].copy()
        self.state.desired_head_q = READY_POSE[HEAD_SLICE].copy()

        logging.info("Sent ready pose")
        self.state.is_initialized = True
        self.state.event_right_a = False

    def _send_torso_zero(self):
        """텔레옵 기본 포즈 (torso 80/60 + arms 140)."""
        torso_q = np.deg2rad([0.0, 45.0, -80.0, 60.0, 0.0, 0.0])
        right_arm_q = np.deg2rad([0.0, -5.0, 0.0, -140.0, 0.0, 70.0, 0.0])
        left_arm_q = np.deg2rad([0.0, 5.0, 0.0, -140.0, 0.0, 70.0, 0.0])

        self.state.desired_torso_q = torso_q

        if self._joint_cmd_pub is not None:
            msg = self._JointState()
            msg.name = list(JOINT_NAMES)
            pose = READY_POSE.copy()
            pose[TORSO_SLICE] = torso_q
            pose[RIGHT_ARM_SLICE] = right_arm_q
            pose[LEFT_ARM_SLICE] = left_arm_q
            pose[GRIPPER_SLICE] = [50.0, -50.0]  # open torque
            msg.position = pose.tolist()
            self._joint_cmd_pub.publish(msg)

        logging.info("Sent teleop default pose (Y)")
        self.state.event_left_y = False

    def _send_cmd_vel(self):
        """모바일 베이스 속도 명령."""
        if self._cmd_vel_pub is None:
            return

        msg = self._Twist()
        msg.linear.x = float(-self.state.linear_velocity[0])
        msg.linear.y = float(-self.state.linear_velocity[1])
        msg.angular.z = float(-self.state.angular_velocity)
        self._cmd_vel_pub.publish(msg)

    # ── ZMQ 발행 ──────────────────────────────────────

    def _publish_zmq(self):
        """ZMQ PUB으로 VR 상태 발행 (데이터 수집 호환)."""
        if self.zmq_socket is None:
            return

        # rby1-examples-vr-teleop과 동일한 VRControlState 형식으로 발행
        try:
            from sys import path as sys_path
            import os
            vr_teleop_path = os.path.join(
                os.path.dirname(__file__), "..",
                "rby1-examples-vr-teleop", "python")
            if vr_teleop_path not in sys_path:
                sys_path.insert(0, vr_teleop_path)
            from vr_control_state import VRControlState

            vs = VRControlState()
            vs.joint_positions = self.state.joint_positions
            vs.controller_state = self.state.controller_state
            vs.is_right_following = self.state.is_right_following
            vs.is_left_following = self.state.is_left_following
            vs.right_ee_current_pose = self.state.right_ee_current
            vs.left_ee_current_pose = self.state.left_ee_current
            vs.right_controller_current_pose = self.state.right_controller_current
            vs.left_controller_current_pose = self.state.left_controller_current
            vs.mobile_linear_velocity = self.state.linear_velocity
            vs.mobile_angular_velocity = self.state.angular_velocity
            vs.is_initialized = self.state.is_initialized

            self.zmq_socket.send(pickle.dumps(vs))
        except Exception:
            # VRControlState import 실패 시 간단한 dict 전송
            self.zmq_socket.send(pickle.dumps({
                "joint_positions": self.state.joint_positions,
                "controller_state": self.state.controller_state,
                "is_right_following": self.state.is_right_following,
                "right_ee_current": self.state.right_ee_current,
                "left_ee_current": self.state.left_ee_current,
            }))

    # ── 메인 루프 ─────────────────────────────────────

    def run(self):
        """메인 제어 루프."""
        self._running = True

        # SIGTERM → 깔끔한 종료 (timeout 명령 대응)
        def _sigterm_handler(signum, frame):
            self._running = False
        signal.signal(signal.SIGTERM, _sigterm_handler)

        logging.info("=== Sim VR Teleop Started ===")
        logging.info("VR Grip 버튼을 눌러 로봇 팔을 제어하세요")
        logging.info("VR A 버튼 → 레디 포즈 | VR B 버튼 → 정지")

        next_time = time.monotonic()

        try:
            while self._running:
                now = time.monotonic()
                if now < next_time:
                    time.sleep(next_time - now)
                next_time += self.dt

                # ROS2 콜백 처리
                if self.ros_node is not None:
                    try:
                        self._rclpy.spin_once(self.ros_node, timeout_sec=0)
                    except Exception:
                        pass

                # ① FK 계산
                self._compute_fk()

                # ② VR 입력 처리
                self._process_vr_input()

                # ③ 레디 포즈 이벤트
                if self.state.event_right_a:
                    self._send_ready_pose()
                    # 레디 포즈에서 EE 잠금 초기화
                    self.state.right_locked = self.state.right_ee_current.copy()
                    self.state.left_locked = self.state.left_ee_current.copy()
                    self.state.torso_locked = self.state.torso_current.copy()
                    continue

                # ③-b 토르소 제로 포즈 이벤트
                if self.state.event_left_y:
                    self._send_torso_zero()
                    self.state.right_locked = self.state.right_ee_current.copy()
                    self.state.left_locked = self.state.left_ee_current.copy()
                    continue

                if not self.state.is_initialized:
                    continue

                # ④ EE 목표 계산
                right_target, left_target = self._compute_ee_targets()

                # ⑤ IK → 관절 위치
                right_q = self._jacobian_ik(
                    right_target, "right",
                    self.state.joint_positions[RIGHT_ARM_SLICE])
                left_q = self._jacobian_ik(
                    left_target, "left",
                    self.state.joint_positions[LEFT_ARM_SLICE])

                # ⑥ ROS2 명령 발행
                self._send_joint_commands(right_q, left_q)
                self._send_cmd_vel()

                # ⑦ ZMQ 발행
                self._publish_zmq()

        except KeyboardInterrupt:
            logging.info("Interrupted")
        finally:
            self._running = False
            logging.info("=== Sim VR Teleop Stopped ===")

    def stop(self):
        self._running = False


# ── 유틸리티 ──────────────────────────────────────────

def _pose_to_se3(position, rotation_quat):
    """VR 포즈 → SE(3)."""
    T = np.eye(4)
    T[:3, :3] = R.from_quat(rotation_quat).as_matrix()
    T[:3, 3] = position
    return T


# ── CLI ───────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="시뮬레이션 VR 원격조작 브리지 — Meta Quest → Isaac Sim/MuJoCo")

    parser.add_argument("--local_ip", type=str, default=None,
                        help="이 PC의 네트워크 IP (미지정 시 자동 감지)")
    parser.add_argument("--meta_quest_ip", type=str, default="",
                        help="Meta Quest의 IP (빈 문자열이면 UDP 비활성)")
    parser.add_argument("-s", "--server", type=str, default="tcp://*:5555",
                        help="ZMQ PUB 바인드 주소 (기본: tcp://*:5555)")
    parser.add_argument("--dummy", action="store_true",
                        help="VR 없이 테스트 (더미 모드)")

    args = parser.parse_args()

    if args.local_ip is None:
        args.local_ip = _get_local_ip()
        logging.info(f"Local IP 자동 감지: {args.local_ip}")

    if not args.meta_quest_ip and not args.dummy:
        args.dummy = True
        logging.info("meta_quest_ip 미지정 → dummy 모드")

    teleop = SimVRTeleop(args)
    teleop.setup()
    teleop.run()


if __name__ == "__main__":
    main()
