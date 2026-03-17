#!/usr/bin/env python3
"""
Joint-position inference client for door opening task.

Based on infer_joint.py but adapted for the door_test.xml scene.
Success = door_hinge joint > threshold (door opened).

Usage:
  # Start server first:
  cd openpi && PYTHONPATH=src python3 scripts/serve_policy.py --port 8000 \
      policy:checkpoint --policy.config pi05_rby1_door_action_lora \
      --policy.dir /path/to/checkpoint

  # Then run inference:
  python3 infer_door.py --prompt "Open the door" --scene /path/to/door_test.xml
"""

import argparse
import math
import random
import subprocess
import time
import sys
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np

from openpi_client import websocket_client_policy


class FFmpegWriter:
    """Write BGR frames to H.264 MP4 via ffmpeg pipe."""

    def __init__(self, path, fps, width, height):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.proc = subprocess.Popen(
            [
                "ffmpeg", "-y",
                "-f", "rawvideo", "-vcodec", "rawvideo",
                "-s", f"{width}x{height}", "-pix_fmt", "bgr24",
                "-r", str(fps),
                "-i", "-",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-preset", "fast", "-crf", "23",
                path,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def write(self, frame):
        try:
            self.proc.stdin.write(frame.tobytes())
        except BrokenPipeError:
            stderr = self.proc.stderr.read().decode() if self.proc.stderr else ""
            raise RuntimeError(f"FFmpeg died. stderr:\n{stderr}")

    def release(self):
        self.proc.stdin.close()
        self.proc.wait()


# ─── Robot Config ─────────────────────────────────────────────────

RIGHT_ARM_NAMES = [f"right_arm_{i}" for i in range(7)]
LEFT_ARM_NAMES = [f"left_arm_{i}" for i in range(7)]

READY_POSE_DEG = {
    **{f"torso_{i}": v for i, v in enumerate([0, 45, -90, 45, 0, 0])},
    **{f"right_arm_{i}": v for i, v in enumerate([1.5, -5.0, 0.0, -113.4, -0.2, 70.7, 0.0])},
    **{f"left_arm_{i}": v for i, v in enumerate([4.2, 9.1, 0.7, -118.5, 3.9, 69.0, -0.7])},
    "head_0": 0,
    "head_1": 55,
}

CONTROL_HZ = 30
OPEN_LOOP_STEPS = 30
ACTION_STRIDE = 2
DOOR_SUCCESS_THRESHOLD = 0.03  # door_hinge > 0.03 rad (~1.7°)
HANDLE_GRASP_DIST = 0.05       # gripper midpoint must be within 5cm of handle axis

# Impedance parameters
IMP_KP = 50.0
IMP_KV = 10.0
IMP_TORQUE_LIMIT = 80.0


class DoorInferenceEnv:
    """MuJoCo environment for door opening with joint-position policy."""

    def __init__(self, scene_path, host, port, prompt, cam_w=640, cam_h=480, hinge_filter="both"):
        self.prompt = prompt
        self.cam_w = cam_w
        self.cam_h = cam_h
        self._hinge_filter = hinge_filter

        # Load MuJoCo
        self.model = mujoco.MjModel.from_xml_path(scene_path)
        self.data = mujoco.MjData(self.model)

        # Camera renderers (3 cameras)
        self.renderer_head = mujoco.Renderer(self.model, cam_h, cam_w)
        self.renderer_right = mujoco.Renderer(self.model, cam_h, cam_w)
        self.renderer_left = mujoco.Renderer(self.model, cam_h, cam_w)

        # Joint name → qpos/dof/actuator index caches
        all_joints = (
            [f"torso_{i}" for i in range(6)] +
            RIGHT_ARM_NAMES + LEFT_ARM_NAMES +
            ["head_0", "head_1", "right_gripper", "left_gripper"]
        )
        _qpos_map = {"right_gripper": "gripper_finger_r2",
                      "left_gripper": "gripper_finger_l1"}
        self._jnt_qpos = {}
        self._jnt_dof = {}
        for jn in all_joints:
            mj_jn = _qpos_map.get(jn, jn)
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, mj_jn)
            if jid >= 0:
                self._jnt_qpos[jn] = self.model.jnt_qposadr[jid]
                self._jnt_dof[jn] = self.model.jnt_dofadr[jid]

        _act_map = {
            **{f"torso_{i}": f"link{i+1}_act" for i in range(6)},
            **{f"right_arm_{i}": f"right_arm_{i+1}_act" for i in range(7)},
            **{f"left_arm_{i}": f"left_arm_{i+1}_act" for i in range(7)},
            "head_0": "head_0_act", "head_1": "head_1_act",
            "right_gripper": "right_finger_act",
            "left_gripper": "left_finger_act",
        }
        self._jnt_act = {}
        for jn, aname in _act_map.items():
            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
            if aid >= 0:
                self._jnt_act[jn] = aid

        # Arm impedance map
        self._arm_imp_map = []
        for jn in RIGHT_ARM_NAMES + LEFT_ARM_NAMES:
            aid = self._jnt_act.get(jn)
            qidx = self._jnt_qpos.get(jn)
            didx = self._jnt_dof.get(jn)
            if aid is not None and qidx is not None and didx is not None:
                self._arm_imp_map.append((jn, aid, qidx, didx))

        self._arm_targets = {}

        # Door hinge joint index
        djid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "door_hinge")
        if djid >= 0:
            self._door_qpos_idx = self.model.jnt_qposadr[djid]
        else:
            raise RuntimeError("door_hinge joint not found in scene!")

        # Door root body for randomization
        self._door_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "rs_door_root")

        # Gripper finger bodies + handle site for grasp check
        self._r_finger1_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ee_finger_r1")
        self._r_finger2_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ee_finger_r2")
        self._l_finger1_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ee_finger_l1")
        self._l_finger2_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ee_finger_l2")
        self._handle_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "door_handle")
        self._handle_base_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "rs_door_handle_base")

        # Policy client
        self.policy = websocket_client_policy.WebsocketClientPolicy(
            host=host, port=port)

        # Init
        self._init_pose()

    def _init_pose(self):
        """Set robot to ready pose."""
        self.data.qpos[:3] = [0.0, 0.0, 0.0]
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]

        for jn, deg in READY_POSE_DEG.items():
            rad = math.radians(deg)
            idx = self._jnt_qpos.get(jn)
            if idx is not None:
                self.data.qpos[idx] = rad
            if jn in frozenset(RIGHT_ARM_NAMES + LEFT_ARM_NAMES):
                self._arm_targets[jn] = rad
            else:
                aid = self._jnt_act.get(jn)
                if aid is not None:
                    self.data.ctrl[aid] = rad

        mujoco.mj_forward(self.model, self.data)
        self._compute_impedance()

    def _compute_impedance(self):
        for jn, aid, qidx, didx in self._arm_imp_map:
            target = self._arm_targets.get(jn, self.data.qpos[qidx])
            q = self.data.qpos[qidx]
            dq = self.data.qvel[didx]
            bias = self.data.qfrc_bias[didx]
            tau = bias + IMP_KP * (target - q) - IMP_KV * dq
            tau = max(-IMP_TORQUE_LIMIT, min(IMP_TORQUE_LIMIT, tau))
            self.data.ctrl[aid] = tau

    def get_joint_state(self):
        """Get 16-dim joint state: right_arm(7) + left_arm(7) + right_grip(1) + left_grip(1)."""
        state = np.zeros(16, dtype=np.float32)
        for i, jn in enumerate(RIGHT_ARM_NAMES):
            state[i] = self.data.qpos[self._jnt_qpos[jn]]
        for i, jn in enumerate(LEFT_ARM_NAMES):
            state[7 + i] = self.data.qpos[self._jnt_qpos[jn]]
        r_grip = self.data.qpos[self._jnt_qpos["right_gripper"]]
        l_grip = self.data.qpos[self._jnt_qpos["left_gripper"]]
        state[14] = np.clip(1.0 - r_grip / 0.05, 0.0, 1.0)
        state[15] = np.clip(1.0 + l_grip / 0.05, 0.0, 1.0)
        return state

    def _randomize_door(self):
        """Match sim_launch.py _randomize_door(): hinge side, panel color,
        handle shape/color, door position offset."""
        model = self.model

        # --- 0. Hinge side: 50/50 left/right (unless filtered) ---
        if self._hinge_filter == "right":
            hinge_side = "right"
        elif self._hinge_filter == "left":
            hinge_side = "left"
        else:
            hinge_side = "right" if np.random.rand() < 0.5 else "left"
        hinge_pos_x = 0.525 if hinge_side == "right" else -0.525
        hinge_axis_z = 1.0 if hinge_side == "right" else -1.0
        latch_x = -0.34 if hinge_side == "right" else 0.34

        hinge_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "door_hinge")
        if hinge_id >= 0:
            model.jnt_pos[hinge_id][0] = hinge_pos_x
            model.jnt_axis[hinge_id][:] = [0.0, 0.0, hinge_axis_z]

        latch_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "rs_door_latch")
        if latch_body_id >= 0:
            model.body_pos[latch_body_id][0] = latch_x

        # --- 1. Panel color: beige / white / gray ---
        panel_palette = np.array([
            [0.92, 0.88, 0.78, 1.0],
            [1.00, 1.00, 1.00, 1.0],
            [0.72, 0.72, 0.72, 1.0],
        ], dtype=np.float64)
        panel_rgba = panel_palette[np.random.randint(0, len(panel_palette))]

        panel_mat_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, "rs_door_dark_wood")
        if panel_mat_id >= 0:
            model.mat_rgba[panel_mat_id] = panel_rgba
        panel_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "rs_door_panel_geom")
        if panel_geom_id >= 0:
            model.geom_rgba[panel_geom_id] = panel_rgba

        for fname in ("rs_door_r_frame", "rs_door_l_frame", "rs_partition_r", "rs_partition_l"):
            fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, fname)
            if fid >= 0:
                model.geom_rgba[fid] = [1.0, 1.0, 1.0, 1.0]

        # --- 2. Handle shape ---
        base_r  = float(np.clip(np.random.normal(0.012, 0.003), 0.007, 0.020))
        lever_l = float(np.clip(np.random.normal(0.055, 0.010), 0.035, 0.085))
        lever_w = float(np.clip(np.random.normal(0.008, 0.002), 0.005, 0.014))

        # --- 3. Handle color (grayscale) ---
        handle_gray = float(np.clip(np.random.normal(0.55, 0.22), 0.05, 0.95))

        mirror = -1 if hinge_side == "left" else 1
        base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "rs_door_handle_base")
        lever_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "rs_door_handle")
        if base_id >= 0:
            model.geom_size[base_id][0] = base_r
            model.geom_rgba[base_id] = [handle_gray, handle_gray, handle_gray, 1.0]
        if lever_id >= 0:
            model.geom_size[lever_id][0] = lever_l
            model.geom_size[lever_id][1] = lever_w
            model.geom_size[lever_id][2] = lever_w
            model.geom_pos[lever_id][0] = mirror * lever_l
            model.geom_pos[lever_id][1] = -0.09
            model.geom_rgba[lever_id] = [handle_gray, handle_gray, handle_gray, 1.0]

        handle_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "door_handle")
        if handle_site_id >= 0:
            model.site_pos[handle_site_id][0] = mirror * 0.10
            model.site_pos[handle_site_id][1] = -0.09

        # --- 4. Door root Y (hinge-dependent) + small XY offset ---
        if self._door_body_id >= 0:
            if hinge_side == "right":
                model.body_pos[self._door_body_id][1] = -0.36
            else:
                model.body_pos[self._door_body_id][1] = 0.72

            if not hasattr(self, "_door_root_base_pos"):
                self._door_root_base_pos = model.body_pos[self._door_body_id].copy()
            base_pos = self._door_root_base_pos.copy()
            # Hinge-dependent Y was just set above, save it
            base_pos[1] = model.body_pos[self._door_body_id][1]

            dx = float(np.clip(np.random.normal(0.0, 0.02), -0.04, 0.04))
            dy = float(np.clip(np.random.normal(0.0, 0.02), -0.04, 0.04))
            model.body_pos[self._door_body_id][0] = base_pos[0] + dx
            model.body_pos[self._door_body_id][1] = base_pos[1] + dy
            model.body_pos[self._door_body_id][2] = base_pos[2]

        print(f"  hinge={hinge_side}  panel={panel_rgba[:3]}  handle_gray={handle_gray:.2f} "
              f"r={base_r:.3f} lever={lever_l:.3f}  dx={dx:+.3f} dy={dy:+.3f}")

    def _handle_in_gripper(self):
        """Check if either gripper midpoint is close to the handle axis
        (line segment from base post to lever tip)."""
        # Need both endpoints of the handle axis
        if self._handle_site_id < 0 or self._handle_base_geom_id < 0:
            return False
        tip = self.data.site_xpos[self._handle_site_id]
        base = self.data.geom_xpos[self._handle_base_geom_id]

        def point_to_segment_dist(p, a, b):
            ab = b - a
            ab_sq = np.dot(ab, ab)
            if ab_sq < 1e-12:
                return np.linalg.norm(p - a)
            t = np.clip(np.dot(p - a, ab) / ab_sq, 0.0, 1.0)
            closest = a + t * ab
            return np.linalg.norm(p - closest)

        # Right gripper
        if self._r_finger1_id >= 0 and self._r_finger2_id >= 0:
            r_mid = (self.data.xpos[self._r_finger1_id] + self.data.xpos[self._r_finger2_id]) / 2.0
            if point_to_segment_dist(r_mid, base, tip) < HANDLE_GRASP_DIST:
                return True
        # Left gripper
        if self._l_finger1_id >= 0 and self._l_finger2_id >= 0:
            l_mid = (self.data.xpos[self._l_finger1_id] + self.data.xpos[self._l_finger2_id]) / 2.0
            if point_to_segment_dist(l_mid, base, tip) < HANDLE_GRASP_DIST:
                return True
        return False

    def reset_env(self, randomize_door=False):
        """Reset MuJoCo env. Optionally apply full domain randomization."""
        mujoco.mj_resetData(self.model, self.data)

        if randomize_door:
            self._randomize_door()

        self._init_pose()

        # Settle (2s)
        for _ in range(1000):
            self._compute_impedance()
            mujoco.mj_step(self.model, self.data)

        # Reset base position/velocity
        self.data.qpos[:3] = [0.0, 0.0, 0.0]
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[:6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def render_cameras(self):
        self.renderer_head.update_scene(self.data, camera="head_cam")
        head_rgb = cv2.flip(self.renderer_head.render(), -1)

        self.renderer_left.update_scene(self.data, camera="left_hand_cam")
        left_rgb = self.renderer_left.render().copy()

        self.renderer_right.update_scene(self.data, camera="right_hand_cam")
        right_rgb = self.renderer_right.render().copy()

        return head_rgb, left_rgb, right_rgb

    def get_observation(self, head_rgb, left_rgb, right_rgb):
        state = self.get_joint_state()
        return {
            "images": {
                "cam_high": head_rgb,
                "cam_left_wrist": left_rgb,
                "cam_right_wrist": right_rgb,
            },
            "state": state,
            "prompt": self.prompt,
        }

    def query_policy(self, obs):
        result = self.policy.infer(obs)
        return result["actions"]

    def apply_action(self, action):
        for i, jn in enumerate(RIGHT_ARM_NAMES):
            self._arm_targets[jn] = action[i]
        for i, jn in enumerate(LEFT_ARM_NAMES):
            self._arm_targets[jn] = action[7 + i]

        r_grip_val = float(np.clip(action[14], 0.0, 1.0))
        l_grip_val = float(np.clip(action[15], 0.0, 1.0))
        r_aid = self._jnt_act.get("right_gripper")
        l_aid = self._jnt_act.get("left_gripper")
        if r_aid is not None:
            self.data.ctrl[r_aid] = 50.0 - 150.0 * r_grip_val
        if l_aid is not None:
            self.data.ctrl[l_aid] = -50.0 + 150.0 * l_grip_val

    def run(self, max_steps=300, video_path="door_inference.mp4",
            num_episodes=1, randomize_door=False):
        print(f"\n{'='*60}")
        print(f"  pi0.5 LoRA Inference — Door Opening")
        print(f"{'='*60}")
        print(f"  Prompt: {self.prompt}")
        print(f"  Control: {CONTROL_HZ} Hz, open-loop {OPEN_LOOP_STEPS} steps, stride {ACTION_STRIDE}")
        print(f"  Max steps/episode: {max_steps}")
        print(f"  Episodes: {num_episodes}")
        print(f"  Randomize door: {randomize_door}")
        print(f"  Door success threshold: {DOOR_SUCCESS_THRESHOLD} rad")
        print(f"{'='*60}\n")

        overview_renderer = mujoco.Renderer(self.model, 480, 640)
        vid_w, vid_h = 960, 480
        dt = 1.0 / CONTROL_HZ
        sim_steps_per_action = max(1, int(dt / self.model.opt.timestep))

        base, ext = os.path.splitext(video_path)
        results = []

        for ep in range(num_episodes):
            print(f"\n{'#'*60}")
            print(f"  Episode {ep+1}/{num_episodes}")
            print(f"{'#'*60}")

            if ep == 0 and not randomize_door:
                print("Settling robot (2s)...")
                for _ in range(1000):
                    self._compute_impedance()
                    mujoco.mj_step(self.model, self.data)
                self.data.qpos[:3] = [0.0, 0.0, 0.0]
                self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
                self.data.qvel[:6] = 0.0
                mujoco.mj_forward(self.model, self.data)
            else:
                self.reset_env(randomize_door=randomize_door)

            if num_episodes > 1:
                ep_video_path = f"{base}_ep{ep:02d}{ext}"
            else:
                ep_video_path = video_path
            video_writer = FFmpegWriter(ep_video_path, CONTROL_HZ, vid_w, vid_h)
            print(f"Saving video to: {ep_video_path}")

            step_count = 0
            action_chunk = None
            chunk_idx = 0
            success = False
            ever_grasped = False

            try:
                while step_count < max_steps:
                    t0 = time.time()

                    if action_chunk is None or chunk_idx >= OPEN_LOOP_STEPS:
                        head_rgb, left_rgb, right_rgb = self.render_cameras()
                        obs = self.get_observation(head_rgb, left_rgb, right_rgb)

                        state = self.get_joint_state()
                        door_angle = self.data.qpos[self._door_qpos_idx]
                        print(f"\n[Ep {ep+1} Step {step_count}] Querying policy...")
                        print(f"  State (right_arm): [{', '.join(f'{v:.3f}' for v in state[:7])}]")
                        print(f"  State (left_arm):  [{', '.join(f'{v:.3f}' for v in state[7:14])}]")
                        print(f"  Grippers: R={state[14]:.3f} L={state[15]:.3f}")
                        print(f"  Door angle: {math.degrees(door_angle):.1f}°  ({door_angle:.3f} rad)")

                        action_chunk = self.query_policy(obs)
                        print(f"  Actions shape: {action_chunk.shape}")
                        chunk_idx = 0

                    real_idx = min(chunk_idx * ACTION_STRIDE, len(action_chunk) - 1)
                    action = action_chunk[real_idx]
                    if chunk_idx == 0:
                        print(f"  Action (right_arm): [{', '.join(f'{v:.3f}' for v in action[:7])}]")
                        print(f"  Action (left_arm):  [{', '.join(f'{v:.3f}' for v in action[7:14])}]")
                        print(f"  Action grippers: R={action[14]:.3f} L={action[15]:.3f}")

                    self.apply_action(action)

                    for _ in range(sim_steps_per_action):
                        self._compute_impedance()
                        mujoco.mj_step(self.model, self.data)

                    # Video frame
                    overview_renderer.update_scene(self.data, camera="overview_cam")
                    ov_frame = overview_renderer.render()
                    ov_bgr = cv2.cvtColor(ov_frame, cv2.COLOR_RGB2BGR)

                    h_rgb, l_rgb, r_rgb = self.render_cameras()
                    h_small = cv2.resize(cv2.cvtColor(h_rgb, cv2.COLOR_RGB2BGR), (320, 160))
                    l_small = cv2.resize(cv2.cvtColor(l_rgb, cv2.COLOR_RGB2BGR), (320, 160))
                    r_small = cv2.resize(cv2.cvtColor(r_rgb, cv2.COLOR_RGB2BGR), (320, 160))

                    cv2.putText(h_small, "head", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                    cv2.putText(l_small, "left_wrist", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                    cv2.putText(r_small, "right_wrist", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

                    door_angle = self.data.qpos[self._door_qpos_idx]
                    cv2.putText(ov_bgr, f"ep{ep+1} step{step_count} door:{math.degrees(door_angle):.0f}deg",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                    side_panel = np.vstack([h_small, l_small, r_small])
                    composite = np.hstack([ov_bgr, side_panel])
                    video_writer.write(composite)

                    chunk_idx += 1
                    step_count += 1

                    # Check success: door moved AND handle was grasped (latched)
                    door_angle = self.data.qpos[self._door_qpos_idx]
                    if self._handle_in_gripper():
                        ever_grasped = True
                    if abs(door_angle) > DOOR_SUCCESS_THRESHOLD and ever_grasped:
                        success = True
                        print(f"\n  *** SUCCESS at step {step_count}! door_angle={math.degrees(door_angle):.1f}° grasped=True ***")
                        for _ in range(30):
                            self._compute_impedance()
                            mujoco.mj_step(self.model, self.data)
                            overview_renderer.update_scene(self.data, camera="overview_cam")
                            ov_frame = overview_renderer.render()
                            ov_bgr = cv2.cvtColor(ov_frame, cv2.COLOR_RGB2BGR)
                            cv2.putText(ov_bgr, "SUCCESS", (200, 240),
                                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
                            h_rgb, l_rgb, r_rgb = self.render_cameras()
                            h_small = cv2.resize(cv2.cvtColor(h_rgb, cv2.COLOR_RGB2BGR), (320, 160))
                            l_small = cv2.resize(cv2.cvtColor(l_rgb, cv2.COLOR_RGB2BGR), (320, 160))
                            r_small = cv2.resize(cv2.cvtColor(r_rgb, cv2.COLOR_RGB2BGR), (320, 160))
                            side_panel = np.vstack([h_small, l_small, r_small])
                            composite = np.hstack([ov_bgr, side_panel])
                            video_writer.write(composite)
                        break

                    elapsed = time.time() - t0
                    sleep_time = dt - elapsed
                    if sleep_time > 0:
                        time.sleep(sleep_time)

            except KeyboardInterrupt:
                print("\nInterrupted.")
                video_writer.release()
                break

            video_writer.release()

            final_angle = self.data.qpos[self._door_qpos_idx]
            result_str = f"SUCCESS (step {step_count}, {math.degrees(final_angle):.1f}°)" if success else f"FAIL ({step_count} steps, {math.degrees(final_angle):.1f}°)"
            results.append((ep + 1, success, step_count, final_angle))
            print(f"  Door final angle: {math.degrees(final_angle):.1f}° ({final_angle:.3f} rad)")
            print(f"  Episode {ep+1} done — {result_str}, video: {ep_video_path}")

        overview_renderer.close()

        n_success = sum(1 for r in results if r[1])
        print(f"\n{'='*60}")
        print(f"  Results: {n_success}/{num_episodes} success ({100 * n_success / max(1, num_episodes):.0f}%)")
        print(f"{'='*60}")
        for ep_num, s, steps, angle in results:
            status = "SUCCESS" if s else "FAIL"
            print(f"  Ep {ep_num}: {status} ({steps} steps, {math.degrees(angle):.1f}°)")
        print()


def main():
    parser = argparse.ArgumentParser(description="Joint-position door opening inference")
    parser.add_argument("--scene", type=str,
                        default="/home/user/vr_ws/rby1-mujoco-ros2/models/mujoco/door_test.xml")
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--prompt", type=str, default="Open the door")
    parser.add_argument("--max_steps", type=int, default=500)
    parser.add_argument("--video", type=str, default="door_inference.mp4")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--randomize", action="store_true",
                        help="Randomize door Y position each episode")
    parser.add_argument("--hinge", type=str, default="both",
                        choices=["right", "left", "both"],
                        help="Hinge side filter: right/left/both (default: both)")
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    global ACTION_STRIDE
    ACTION_STRIDE = args.stride

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        print(f"Random seed: {args.seed}")

    env = DoorInferenceEnv(
        scene_path=args.scene,
        host=args.host,
        port=args.port,
        prompt=args.prompt,
        cam_w=640,
        cam_h=480,
        hinge_filter=args.hinge,
    )
    env.run(max_steps=args.max_steps, video_path=args.video,
            num_episodes=args.episodes, randomize_door=args.randomize)


if __name__ == "__main__":
    main()
