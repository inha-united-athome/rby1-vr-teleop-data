#!/usr/bin/env python3
"""
Joint-position inference client for pi0.5-LoRA + RBY1.

This client works with the official serve_policy.py using pi05_rby1_lora config.
Unlike infer_mujoco.py (EEF delta), this sends/receives 16-dim joint positions:
  state/action = [right_arm(7), left_arm(7), right_grip(1), left_grip(1)]

Usage:
  # Start server first:
  cd openpi && python3 scripts/serve_policy.py --port 8001 \\
      policy:checkpoint --policy.config pi05_rby1_lora \\
      --policy.dir /path/to/checkpoint

  # Then run inference:
  python3 infer_joint.py --prompt "Open the drawer" --scene /path/to/scene.xml
"""

import argparse
import math
import random
import time
import sys
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np

from openpi_client import websocket_client_policy

# ─── Robot Config ─────────────────────────────────────────────────

RIGHT_ARM_NAMES = [f"right_arm_{i}" for i in range(7)]
LEFT_ARM_NAMES = [f"left_arm_{i}" for i in range(7)]

READY_POSE_DEG = {
    **{f"torso_{i}": v for i, v in enumerate([0, 45, -90, 45, 0, 0])},
    # Use training data average initial joint positions (degrees)
    **{f"right_arm_{i}": v for i, v in enumerate([1.5, -5.0, 0.0, -113.4, -0.2, 70.7, 0.0])},
    **{f"left_arm_{i}": v for i, v in enumerate([4.2, 9.1, 0.7, -118.5, 3.9, 69.0, -0.7])},
    "head_0": 0,
    "head_1": 55,
}

CONTROL_HZ = 30
OPEN_LOOP_STEPS = 30   # Execute N actions from chunk before re-querying
ACTION_STRIDE = 2      # Skip every N-th action in chunk (1=no skip, 2=2x speed)
SUCCESS_THRESHOLD = -0.10  # middle_level joint < this = drawer opened 10cm+

# Impedance parameters
IMP_KP = 50.0
IMP_KV = 10.0
IMP_TORQUE_LIMIT = 80.0


class JointInferenceEnv:
    """MuJoCo environment with joint-position policy inference."""

    def __init__(self, scene_path, host, port, prompt, cam_w=640, cam_h=480):
        self.prompt = prompt
        self.cam_w = cam_w
        self.cam_h = cam_h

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

        # Joint position targets for impedance
        self._arm_targets = {}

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
        """Gravity-compensated impedance: τ = bias + kp*(target-q) - kv*dq."""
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
        # Grippers: normalize to [0, 1] where 0=open, 1=close
        # gripper_finger_r2: range [0, 0.05], qpos=0→closed, qpos=0.05→open
        # gripper_finger_l1: range [-0.05, 0], qpos=0→closed, qpos=-0.05→open
        r_grip = self.data.qpos[self._jnt_qpos["right_gripper"]]
        l_grip = self.data.qpos[self._jnt_qpos["left_gripper"]]
        state[14] = np.clip(1.0 - r_grip / 0.05, 0.0, 1.0)  # 0=open, 1=close
        state[15] = np.clip(1.0 + l_grip / 0.05, 0.0, 1.0)  # 0=open, 1=close
        return state

    def reset_env(self, randomize_cabinet=True):
        """Reset MuJoCo env: robot to ready pose, optionally randomize cabinet Y."""
        mujoco.mj_resetData(self.model, self.data)

        # Randomize cabinet position (Y: -0.30 ~ +0.30)
        if randomize_cabinet:
            cab_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cabinet_root")
            if cab_id >= 0:
                rand_y = random.uniform(-0.30, 0.30)
                self.model.body_pos[cab_id][1] = rand_y
                print(f"  Cabinet Y = {rand_y:+.3f}")

        self._init_pose()

        # Settle (2s)
        for _ in range(1000):
            self._compute_impedance()
            mujoco.mj_step(self.model, self.data)

        # Reset base position/velocity after settle
        self.data.qpos[:3] = [0.0, 0.0, 0.0]
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[:6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def render_cameras(self):
        """Render 3 cameras: head, left wrist, right wrist."""
        self.renderer_head.update_scene(self.data, camera="head_cam")
        head_rgb = self.renderer_head.render().copy()

        self.renderer_left.update_scene(self.data, camera="left_hand_cam")
        left_rgb = self.renderer_left.render().copy()

        self.renderer_right.update_scene(self.data, camera="right_hand_cam")
        right_rgb = self.renderer_right.render().copy()

        return head_rgb, left_rgb, right_rgb

    def get_observation(self, head_rgb, left_rgb, right_rgb):
        """Build observation dict for serve_policy.py.

        create_trained_policy uses empty repack_transforms, so data goes
        directly to RBY1Inputs which expects:
          data["state"], data["images"]["cam_high"], etc.
        """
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
        """Send observation to server, return action chunk (N, 16)."""
        result = self.policy.infer(obs)
        actions = result["actions"]
        return actions

    def apply_action(self, action):
        """Apply 16-dim joint position action.

        action = [right_arm(7), left_arm(7), right_grip(1), left_grip(1)]
        Set arm joints as impedance targets, grippers as direct control.
        """
        # Right arm (indices 0-6)
        for i, jn in enumerate(RIGHT_ARM_NAMES):
            self._arm_targets[jn] = action[i]

        # Left arm (indices 7-13)
        for i, jn in enumerate(LEFT_ARM_NAMES):
            self._arm_targets[jn] = action[7 + i]

        # Grippers: convert close_ratio [0,1] to motor torque
        # Same formula as sim_vr_teleop.py:
        #   right_finger_act: ctrl>0 → open, ctrl<0 → close
        #   left_finger_act:  ctrl<0 → open, ctrl>0 → close
        r_grip_val = float(np.clip(action[14], 0.0, 1.0))  # 0=open, 1=close
        l_grip_val = float(np.clip(action[15], 0.0, 1.0))
        r_aid = self._jnt_act.get("right_gripper")
        l_aid = self._jnt_act.get("left_gripper")
        if r_aid is not None:
            self.data.ctrl[r_aid] = 50.0 - 150.0 * r_grip_val   # open=+50, close=-100
        if l_aid is not None:
            self.data.ctrl[l_aid] = -50.0 + 150.0 * l_grip_val  # open=-50, close=+100

    def run(self, max_steps=300, video_path="lora_inference.mp4",
             num_episodes=1, randomize_cabinet=False):
        """Main inference loop with multi-episode support."""
        print(f"\n{'='*60}")
        print(f"  pi0.5 LoRA Inference — Joint Position Control")
        print(f"{'='*60}")
        print(f"  Prompt: {self.prompt}")
        print(f"  Control: {CONTROL_HZ} Hz, open-loop {OPEN_LOOP_STEPS} steps, stride {ACTION_STRIDE}")
        print(f"  State/Action: 16-dim joint positions")
        print(f"  Max steps/episode: {max_steps}")
        print(f"  Episodes: {num_episodes}")
        print(f"  Randomize cabinet: {randomize_cabinet}")
        print(f"{'='*60}\n")

        overview_renderer = mujoco.Renderer(self.model, 480, 640)
        vid_w, vid_h = 960, 480
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        dt = 1.0 / CONTROL_HZ
        sim_steps_per_action = max(1, int(dt / self.model.opt.timestep))

        # Derive per-episode video path
        base, ext = os.path.splitext(video_path)
        results = []  # (ep_num, success, steps)

        for ep in range(num_episodes):
            print(f"\n{'#'*60}")
            print(f"  Episode {ep+1}/{num_episodes}")
            print(f"{'#'*60}")

            # Reset env (randomize on episodes after the first, or always if requested)
            if ep == 0 and not randomize_cabinet:
                # First episode without randomization: just settle
                print("Settling robot (2s)...")
                for _ in range(1000):
                    self._compute_impedance()
                    mujoco.mj_step(self.model, self.data)
                self.data.qpos[:3] = [0.0, 0.0, 0.0]
                self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
                self.data.qvel[:6] = 0.0
                mujoco.mj_forward(self.model, self.data)
            else:
                self.reset_env(randomize_cabinet=randomize_cabinet)

            # Video writer for this episode
            if num_episodes > 1:
                ep_video_path = f"{base}_ep{ep:02d}{ext}"
            else:
                ep_video_path = video_path
            video_writer = cv2.VideoWriter(ep_video_path, fourcc, CONTROL_HZ, (vid_w, vid_h))
            print(f"Saving video to: {ep_video_path}")

            step_count = 0
            action_chunk = None
            chunk_idx = 0
            success = False

            # Get middle drawer joint index
            mid_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "middle_level")
            mid_qpos_idx = self.model.jnt_qposadr[mid_jnt_id] if mid_jnt_id >= 0 else None

            try:
                while step_count < max_steps:
                    t0 = time.time()

                    # Query policy if needed
                    if action_chunk is None or chunk_idx >= OPEN_LOOP_STEPS:
                        head_rgb, left_rgb, right_rgb = self.render_cameras()
                        obs = self.get_observation(head_rgb, left_rgb, right_rgb)

                        state = self.get_joint_state()
                        print(f"\n[Ep {ep+1} Step {step_count}] Querying policy...")
                        print(f"  State (right_arm): [{', '.join(f'{v:.3f}' for v in state[:7])}]")
                        print(f"  State (left_arm):  [{', '.join(f'{v:.3f}' for v in state[7:14])}]")
                        print(f"  Grippers: R={state[14]:.3f} L={state[15]:.3f}")

                        action_chunk = self.query_policy(obs)
                        print(f"  Actions shape: {action_chunk.shape}")
                        chunk_idx = 0

                    # Execute action (stride: pick every N-th from chunk)
                    real_idx = min(chunk_idx * ACTION_STRIDE, len(action_chunk) - 1)
                    action = action_chunk[real_idx]
                    if chunk_idx == 0:
                        print(f"  Action (right_arm): [{', '.join(f'{v:.3f}' for v in action[:7])}]")
                        print(f"  Action (left_arm):  [{', '.join(f'{v:.3f}' for v in action[7:14])}]")
                        print(f"  Action grippers: R={action[14]:.3f} L={action[15]:.3f}")

                    self.apply_action(action)

                    # Step sim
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

                    cv2.putText(h_small, "head", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,255,0), 1)
                    cv2.putText(l_small, "left_wrist", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,255,0), 1)
                    cv2.putText(r_small, "right_wrist", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,255,0), 1)
                    cv2.putText(ov_bgr, f"ep{ep+1} step{step_count}", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

                    side_panel = np.vstack([h_small, l_small, r_small])
                    composite = np.hstack([ov_bgr, side_panel])
                    video_writer.write(composite)

                    chunk_idx += 1
                    step_count += 1

                    # Check success: middle drawer opened enough
                    if mid_qpos_idx is not None:
                        drawer_pos = self.data.qpos[mid_qpos_idx]
                        if drawer_pos < SUCCESS_THRESHOLD:
                            success = True
                            print(f"\n  *** SUCCESS at step {step_count}! drawer_pos={drawer_pos:.4f} ***")
                            # Record a few more frames then stop
                            for _ in range(30):
                                self._compute_impedance()
                                mujoco.mj_step(self.model, self.data)
                                overview_renderer.update_scene(self.data, camera="overview_cam")
                                ov_frame = overview_renderer.render()
                                ov_bgr = cv2.cvtColor(ov_frame, cv2.COLOR_RGB2BGR)
                                cv2.putText(ov_bgr, "SUCCESS", (200, 240),
                                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,255,0), 3)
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
            result_str = f"SUCCESS (step {step_count})" if success else f"FAIL ({step_count} steps)"
            results.append((ep+1, success, step_count))
            print(f"  Episode {ep+1} done — {result_str}, video: {ep_video_path}")

        overview_renderer.close()

        # Summary
        n_success = sum(1 for _, s, _ in results if s)
        print(f"\n{'='*60}")
        print(f"  Results: {n_success}/{num_episodes} success ({100*n_success/max(1,num_episodes):.0f}%)")
        print(f"{'='*60}")
        for ep_num, s, steps in results:
            print(f"  Ep {ep_num}: {'SUCCESS' if s else 'FAIL'} ({steps} steps)")
        print()


def main():
    parser = argparse.ArgumentParser(description="Joint-position pi0.5 LoRA inference")
    parser.add_argument("--scene", type=str,
                        default="/home/user/vr_ws/rby1-mujoco-ros2/models/mujoco/base_rby1.xml")
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--prompt", type=str, default="Open the drawer")
    parser.add_argument("--max_steps", type=int, default=300)
    parser.add_argument("--video", type=str, default="lora_inference.mp4")
    parser.add_argument("--episodes", type=int, default=1,
                        help="Number of episodes to run")
    parser.add_argument("--randomize", action="store_true",
                        help="Randomize cabinet Y position each episode")
    parser.add_argument("--stride", type=int, default=2,
                        help="Action stride: execute every N-th action from chunk (default: 2)")
    args = parser.parse_args()

    global ACTION_STRIDE
    ACTION_STRIDE = args.stride

    env = JointInferenceEnv(
        scene_path=args.scene,
        host=args.host,
        port=args.port,
        prompt=args.prompt,
        cam_w=640,
        cam_h=480,
    )
    env.run(max_steps=args.max_steps, video_path=args.video,
            num_episodes=args.episodes, randomize_cabinet=args.randomize)


if __name__ == "__main__":
    main()
