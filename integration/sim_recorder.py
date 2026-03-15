#!/usr/bin/env python3
"""
MuJoCo 시뮬레이터 VR 텔레옵 데이터 레코더  — LeRobot v3 형식

sim_launch.py + sim_vr_teleop.py와 함께 실행하여
로봇 state, action, 카메라 이미지를 **LeRobot v3** 형식으로 기록합니다.
(lerobot 패키지 없이 pyarrow + ffmpeg로 직접 생성)

출력 구조 (rby1_20260213 동일):
  <root>/
    data/chunk-000/file-000.parquet      # state, action, indices ...
    videos/observation.images.<cam>/chunk-000/file-000.mp4
    meta/info.json
    meta/stats.json
    meta/tasks.parquet
    meta/episodes/chunk-000/file-000.parquet

ROS2 토픽:
  /joint_states       → observation.state  (16)
  /joint_commands     → action             (16)
  /head_cam/image     → observation.images.head_cam
  /right_hand_cam/image → observation.images.right_hand_cam
  /left_hand_cam/image  → observation.images.left_hand_cam

사용법:
  # 터미널 1: 시뮬 + VR 텔레옵
  cd rby1-mujoco-ros2 && bash run_simul.sh --teleop vr --envs home ...

  # 터미널 2: 녹화
  source /opt/ros/humble/setup.bash && source venv/bin/activate
  python integration/sim_recorder.py --task "Pick up mustard" --episodes 5

키보드 조작:
  SPACE : 녹화 시작/일시정지
  ENTER : 에피소드 저장 → 다음
  R     : 현재 에피소드 취소 (재녹화)
  Q     : 종료
"""

import argparse
import logging
import os
import sys
import time
import signal
import json
import subprocess
import threading
import select
import termios
import tty
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# ─── 관절 이름 ──────────────────────────────────────────
ARM_JOINT_NAMES = (
    [f"right_arm_{i}" for i in range(7)] +
    [f"left_arm_{i}" for i in range(7)]
)

STATE_NAMES = [f"{n}.pos" for n in ARM_JOINT_NAMES] + [
    "right_gripper.pos", "left_gripper.pos"
]

EEF_NAMES = [
    "right_eef.x", "right_eef.y", "right_eef.z",
    "right_eef.roll", "right_eef.pitch", "right_eef.yaw",
    "left_eef.x", "left_eef.y", "left_eef.z",
    "left_eef.roll", "left_eef.pitch", "left_eef.yaw",
]

CAMERA_NAMES = ["head_cam", "right_hand_cam", "left_hand_cam"]
CAMERA_NAMES_224 = [f"{c}_224" for c in CAMERA_NAMES]
ALL_CAMERA_KEYS = CAMERA_NAMES + CAMERA_NAMES_224
CAMERA_TOPIC_MAP = {
    "head_cam": "/head_cam/image",
    "right_hand_cam": "/right_hand_cam/image",
    "left_hand_cam": "/left_hand_cam/image",
}

MAX_EPISODE_DURATION = 300  # 5분


# ─── LeRobot v3 Writer ─────────────────────────────────
class LeRobotWriter:
    """lerobot 패키지 없이 LeRobot v3 형식으로 데이터셋 작성."""

    def __init__(self, root: Path, fps: int, task: str, use_camera: bool,
                 cam_height: int = 480, cam_width: int = 640):
        self.root = root
        self.fps = fps
        self.task = task
        self.use_camera = use_camera
        self.cam_h = cam_height
        self.cam_w = cam_width

        # 에피소드별 누적
        self.all_frames = []          # list of dicts per frame
        self.ep_frame_counts = []     # frames per episode
        self.ep_images = {}           # cam_name → list of list of np.ndarray

        for cam in ALL_CAMERA_KEYS:
            self.ep_images[cam] = []

        # 디렉토리 생성
        (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
        (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
        if use_camera:
            for cam in ALL_CAMERA_KEYS:
                (root / "videos" / f"observation.images.{cam}" / "chunk-000").mkdir(
                    parents=True, exist_ok=True)

    def add_episode(self, states, actions, eef_poses, images, ep_idx):
        """에피소드 데이터를 내부 버퍼에 추가."""
        T = len(states)
        global_offset = sum(self.ep_frame_counts)

        for i in range(T):
            frame = {
                "observation.state": states[i].tolist(),
                "action": actions[i].tolist(),
                "observation.eef_pos": eef_poses[i].tolist() if i < len(eef_poses) else [0.0]*12,
                "timestamp": float(i) / self.fps,
                "frame_index": i,
                "episode_index": ep_idx,
                "index": global_offset + i,
                "task_index": 0,
            }
            self.all_frames.append(frame)

        self.ep_frame_counts.append(T)

        # 이미지 저장: ffmpeg로 mp4 인코딩
        if self.use_camera:
            for cam in ALL_CAMERA_KEYS:
                frames = images.get(cam, [])
                self.ep_images[cam].append(frames)

    def finalize(self):
        """모든 에피소드를 파일로 저장."""
        self._write_parquet()
        if self.use_camera:
            self._write_videos()
        self._write_meta()
        self._write_stats()
        self._write_tasks()
        self._write_episodes()
        logging.info(f"LeRobot v3 dataset saved: {self.root}")

    # ── Parquet ──
    def _write_parquet(self):
        if not self.all_frames:
            return

        dim = len(STATE_NAMES)
        eef_dim = len(EEF_NAMES)
        arrays = {
            "observation.state": pa.array(
                [f["observation.state"] for f in self.all_frames],
                type=pa.list_(pa.float32(), dim)),
            "action": pa.array(
                [f["action"] for f in self.all_frames],
                type=pa.list_(pa.float32(), dim)),
            "observation.eef_pos": pa.array(
                [f["observation.eef_pos"] for f in self.all_frames],
                type=pa.list_(pa.float32(), eef_dim)),
            "timestamp": pa.array(
                [f["timestamp"] for f in self.all_frames], type=pa.float32()),
            "frame_index": pa.array(
                [f["frame_index"] for f in self.all_frames], type=pa.int64()),
            "episode_index": pa.array(
                [f["episode_index"] for f in self.all_frames], type=pa.int64()),
            "index": pa.array(
                [f["index"] for f in self.all_frames], type=pa.int64()),
            "task_index": pa.array(
                [f["task_index"] for f in self.all_frames], type=pa.int64()),
        }

        table = pa.table(arrays)
        pq.write_table(table, self.root / "data" / "chunk-000" / "file-000.parquet")

    # ── Videos (ffmpeg) ──
    @staticmethod
    def _probe_encoder():
        """사용 가능한 가장 빠른 인코더를 선택: h264_nvenc > libx264."""
        for enc in ("h264_nvenc", "libx264"):
            try:
                p = subprocess.run(
                    ["ffmpeg", "-hide_banner", "-f", "lavfi", "-i",
                     "nullsrc=s=64x64:d=0.04:r=25", "-c:v", enc,
                     "-f", "null", "-"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    timeout=10)
                if p.returncode == 0:
                    return enc
            except Exception:
                continue
        return "libx264"  # 최후 fallback

    def _write_videos(self):
        encoder = self._probe_encoder()
        logging.info(f"Video encoder: {encoder}")
        self._video_codec = "h264"  # 메타데이터용

        for cam in ALL_CAMERA_KEYS:
            all_ep_frames = self.ep_images[cam]
            all_frames = []
            for ep_frames in all_ep_frames:
                all_frames.extend(ep_frames)

            if not all_frames:
                continue

            h, w = all_frames[0].shape[:2]
            out_path = (self.root / "videos" / f"observation.images.{cam}" /
                        "chunk-000" / "file-000.mp4")

            # 인코더별 옵션
            if encoder == "h264_nvenc":
                enc_opts = ["-c:v", "h264_nvenc", "-preset", "p4",
                            "-rc", "constqp", "-qp", "26"]
            else:
                enc_opts = ["-c:v", "libx264", "-preset", "fast", "-crf", "23"]

            cmd = [
                "ffmpeg", "-y",
                "-f", "rawvideo",
                "-vcodec", "rawvideo",
                "-pix_fmt", "rgb24",
                "-s", f"{w}x{h}",
                "-r", str(self.fps),
                "-i", "pipe:0",
                *enc_opts,
                "-pix_fmt", "yuv420p",
                str(out_path),
            ]

            proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for frame in all_frames:
                proc.stdin.write(frame.tobytes())
            proc.stdin.close()
            proc.wait()

            if proc.returncode != 0:
                logging.warning(f"ffmpeg failed for {cam}, returncode={proc.returncode}")

    # ── meta/info.json ──
    def _write_meta(self):
        total_frames = sum(self.ep_frame_counts)
        num_episodes = len(self.ep_frame_counts)

        features = {
            "observation.state": {
                "dtype": "float32",
                "shape": [len(STATE_NAMES)],
                "names": {"motors": STATE_NAMES},
            },
            "action": {
                "dtype": "float32",
                "shape": [len(STATE_NAMES)],
                "names": {"motors": STATE_NAMES},
            },
            "observation.eef_pos": {
                "dtype": "float32",
                "shape": [len(EEF_NAMES)],
                "names": {"coords": EEF_NAMES},
            },
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        }

        if self.use_camera:
            codec = getattr(self, '_video_codec', 'h264')
            for cam in CAMERA_NAMES:
                features[f"observation.images.{cam}"] = {
                    "dtype": "video",
                    "shape": [self.cam_h, self.cam_w, 3],
                    "names": ["height", "width", "channels"],
                    "info": {
                        "video.height": self.cam_h,
                        "video.width": self.cam_w,
                        "video.codec": codec,
                        "video.pix_fmt": "yuv420p",
                        "video.is_depth_map": False,
                        "video.fps": self.fps,
                        "video.channels": 3,
                        "has_audio": False,
                    },
                }
                # 224x224 리사이즈
                features[f"observation.images.{cam}_224"] = {
                    "dtype": "video",
                    "shape": [224, 224, 3],
                    "names": ["height", "width", "channels"],
                    "info": {
                        "video.height": 224,
                        "video.width": 224,
                        "video.codec": codec,
                        "video.pix_fmt": "yuv420p",
                        "video.is_depth_map": False,
                        "video.fps": self.fps,
                        "video.channels": 3,
                        "has_audio": False,
                    },
                }

        info = {
            "codebase_version": "v3.0",
            "robot_type": "rby1",
            "total_episodes": num_episodes,
            "total_frames": total_frames,
            "total_tasks": 1,
            "chunks_size": 1000,
            "data_files_size_in_mb": 0,
            "video_files_size_in_mb": 0,
            "fps": self.fps,
            "splits": {"train": f"0:{num_episodes}"},
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            "features": features,
        }

        with open(self.root / "meta" / "info.json", "w") as f:
            json.dump(info, f, indent=4)

    # ── meta/stats.json ──
    def _write_stats(self):
        if not self.all_frames:
            return

        states = np.array([f["observation.state"] for f in self.all_frames], dtype=np.float32)
        actions = np.array([f["action"] for f in self.all_frames], dtype=np.float32)

        def arr_stats(arr, key):
            return {
                key: {
                    "mean": arr.mean(axis=0).tolist(),
                    "std": arr.std(axis=0).tolist(),
                    "min": arr.min(axis=0).tolist(),
                    "max": arr.max(axis=0).tolist(),
                }
            }

        eef = np.array([f["observation.eef_pos"] for f in self.all_frames], dtype=np.float32)

        stats = {}
        stats.update(arr_stats(states, "observation.state"))
        stats.update(arr_stats(actions, "action"))
        stats.update(arr_stats(eef, "observation.eef_pos"))

        with open(self.root / "meta" / "stats.json", "w") as f:
            json.dump(stats, f, indent=4)

    # ── meta/tasks.parquet ──
    def _write_tasks(self):
        table = pa.table({
            "task_index": pa.array([0], type=pa.int64()),
            "task": pa.array([self.task], type=pa.string()),
        })
        pq.write_table(table, self.root / "meta" / "tasks.parquet")

    # ── meta/episodes/chunk-000/file-000.parquet ──
    def _write_episodes(self):
        n = len(self.ep_frame_counts)
        table = pa.table({
            "episode_index": pa.array(list(range(n)), type=pa.int64()),
            "tasks": pa.array([[self.task]] * n, type=pa.list_(pa.string())),
            "length": pa.array(self.ep_frame_counts, type=pa.int64()),
        })
        pq.write_table(table, self.root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")


# ─── 키보드 입력 ────────────────────────────────────────
class KeyboardController:
    def __init__(self):
        self._old = None

    def __enter__(self):
        self._old = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())
        return self

    def __exit__(self, *args):
        if self._old:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._old)

    def get_key(self, timeout=0.05):
        rlist, _, _ = select.select([sys.stdin], [], [], timeout)
        if rlist:
            return sys.stdin.read(1)
        return None


# ─── 메인 레코더 ────────────────────────────────────────
class SimRecorder:
    def __init__(self, fps=30, use_camera=True):
        self.fps = fps
        self.use_camera = use_camera

        self._rclpy = None
        self._node = None
        self._lock = threading.Lock()

        self._joint_state = {}
        self._joint_command = {}
        self._eef_pose = np.zeros(12, dtype=np.float32)
        self._images = {}
        self._img_seq = {}       # 카메라별 수신 카운터
        self._img_seq_snap = {}  # 마지막 녹화 시점의 카운터
        self._running = False

    def setup(self):
        import rclpy
        from sensor_msgs.msg import JointState, Image

        self._rclpy = rclpy
        rclpy.init()
        self._node = rclpy.create_node("sim_recorder")

        self._node.create_subscription(
            JointState, "/joint_states", self._js_cb, 10)
        self._node.create_subscription(
            JointState, "/joint_commands", self._jc_cb, 10)

        from std_msgs.msg import Float32MultiArray
        self._node.create_subscription(
            Float32MultiArray, "/eef_poses", self._eef_cb, 10)

        if self.use_camera:
            for cam, topic in CAMERA_TOPIC_MAP.items():
                self._node.create_subscription(
                    Image, topic,
                    lambda msg, cn=cam: self._img_cb(msg, cn), 10)

        self._running = True
        from rclpy.executors import MultiThreadedExecutor
        self._executor = MultiThreadedExecutor(num_threads=4)
        self._executor.add_node(self._node)
        threading.Thread(target=self._spin, daemon=True).start()
        logging.info("SimRecorder ROS2 node ready")

    def _spin(self):
        while self._running:
            self._executor.spin_once(timeout_sec=0.01)

    def _js_cb(self, msg):
        with self._lock:
            for n, p in zip(msg.name, msg.position):
                self._joint_state[n] = float(p)

    def _jc_cb(self, msg):
        with self._lock:
            for n, p in zip(msg.name, msg.position):
                self._joint_command[n] = float(p)

    def _eef_cb(self, msg):
        if len(msg.data) == 12:
            with self._lock:
                self._eef_pose = np.array(msg.data, dtype=np.float32)

    def _img_cb(self, msg, cam_name):
        h, w = msg.height, msg.width
        if msg.encoding in ("bgr8", "rgb8"):
            img = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, w, 3)
            if msg.encoding == "bgr8":
                img = img[:, :, ::-1].copy()
        else:
            return
        with self._lock:
            self._images[cam_name] = img
            self._img_seq[cam_name] = self._img_seq.get(cam_name, 0) + 1

    def _get_state(self):
        with self._lock:
            js = self._joint_state.copy()
        state = [js.get(n, 0.0) for n in ARM_JOINT_NAMES]
        state.append(js.get("right_gripper", js.get("gripper_finger_r2", 0.0)))
        state.append(js.get("left_gripper", js.get("gripper_finger_l1", 0.0)))
        return np.array(state, dtype=np.float32)

    def _get_action(self):
        with self._lock:
            jc = self._joint_command.copy()
        action = [jc.get(n, 0.0) for n in ARM_JOINT_NAMES]
        # Convert gripper torque commands to [0,1] normalized (0=open, 1=close)
        # Sim teleop: R = 50 - 150*close, L = -50 + 150*close
        r_torque = jc.get("right_gripper", 0.0)
        l_torque = jc.get("left_gripper", 0.0)
        action.append(max(0.0, min(1.0, (50.0 - r_torque) / 150.0)))
        action.append(max(0.0, min(1.0, (l_torque + 50.0) / 150.0)))
        return np.array(action, dtype=np.float32)

    def _get_eef(self):
        with self._lock:
            return self._eef_pose.copy()

    def _all_cameras_fresh(self):
        """모든 카메라가 마지막 녹화 이후 새 프레임을 수신했는지 확인."""
        with self._lock:
            for cam in CAMERA_NAMES:
                cur = self._img_seq.get(cam, 0)
                prev = self._img_seq_snap.get(cam, 0)
                if cur <= prev:
                    return False
        return True

    def _get_images(self):
        with self._lock:
            raw = {k: v.copy() for k, v in self._images.items()}
            # 현재 시퀀스 번호 스냅샷
            self._img_seq_snap = dict(self._img_seq)
        # 224x224 center crop + 리사이즈 (비율 유지)
        result = dict(raw)
        for cam, img in raw.items():
            h, w = img.shape[:2]
            crop_size = min(h, w)
            y0 = (h - crop_size) // 2
            x0 = (w - crop_size) // 2
            cropped = img[y0:y0+crop_size, x0:x0+crop_size]
            result[f"{cam}_224"] = cv2.resize(cropped, (224, 224), interpolation=cv2.INTER_AREA)
        return result

    # ── 녹화 루프 ──
    def record_episodes(self, output_dir: Path, task: str, num_episodes: int):
        # 카메라 해상도 감지
        cam_h, cam_w = 480, 640
        if self.use_camera:
            with self._lock:
                for cam in CAMERA_NAMES:
                    if cam in self._images:
                        cam_h, cam_w = self._images[cam].shape[:2]
                        break

        writer = LeRobotWriter(
            root=output_dir, fps=self.fps, task=task,
            use_camera=self.use_camera, cam_height=cam_h, cam_width=cam_w)

        print(f"\n{'='*60}")
        print(f"시뮬레이터 녹화 (LeRobot v3)")
        print(f"{'='*60}")
        print(f"  출력: {output_dir}")
        print(f"  태스크: {task}")
        print(f"  에피소드: {num_episodes}")
        print(f"  FPS: {self.fps}")
        print(f"  state 차원: {len(STATE_NAMES)} (arm 14 + gripper 2)")
        print(f"  카메라: {CAMERA_NAMES if self.use_camera else '비활성'}")
        print(f"  해상도: {cam_h}×{cam_w} + 224×224")
        print(f"{'='*60}\n")

        ep_idx = 0
        with KeyboardController() as kb:
            while ep_idx < num_episodes:
                print(f"--- 에피소드 {ep_idx + 1}/{num_episodes} ---")
                print("SPACE: 녹화  |  ENTER: 저장  |  R: 취소  |  Q: 종료")

                recording = False
                done = False
                cancelled = False
                start_time = None

                buf_states = []
                buf_actions = []
                buf_eef = []
                buf_images = {c: [] for c in ALL_CAMERA_KEYS}

                while not done:
                    key = kb.get_key(timeout=0.05)

                    if key:
                        if key == ' ':
                            recording = not recording
                            if recording:
                                start_time = start_time or time.time()
                                print("▶ 녹화")
                            else:
                                print("⏸ 일시정지")
                        elif key in ('\n', '\r'):
                            if buf_states:
                                done = True
                                print(f"✓ 저장 ({len(buf_states)} 프레임)")
                            else:
                                print("⚠ 프레임 없음")
                        elif key.lower() == 'r':
                            if buf_states:
                                cancelled = True
                                done = True
                                print("✗ 취소")
                            else:
                                print("취소할 것 없음")
                        elif key.lower() == 'q':
                            print("종료")
                            if buf_states:
                                print("현재 에피소드 저장? (y/n): ", end="", flush=True)
                                ck = kb.get_key(timeout=10)
                                if ck and ck.lower() == 'y':
                                    writer.add_episode(
                                        buf_states, buf_actions, buf_eef, buf_images, ep_idx)
                                    ep_idx += 1
                            if ep_idx > 0:
                                print("데이터셋 저장 중...")
                                writer.finalize()
                            print(f"\n{ep_idx} 에피소드 저장됨 → {output_dir}")
                            return

                    if recording:
                        elapsed = time.time() - start_time
                        if elapsed >= MAX_EPISODE_DURATION:
                            print(f"⏱ 최대 시간")
                            done = True
                            continue

                        t0 = time.perf_counter()

                        state = self._get_state()
                        action = self._get_action()
                        eef = self._get_eef()
                        buf_states.append(state)
                        buf_actions.append(action)
                        buf_eef.append(eef)

                        if self.use_camera:
                            # 모든 카메라 새 프레임 대기 (최대 50ms)
                            for _ in range(10):
                                if self._all_cameras_fresh():
                                    break
                                time.sleep(0.005)
                            imgs = self._get_images()
                            # 3개 카메라 모두 있을 때만 이미지 기록
                            if all(cam in imgs for cam in CAMERA_NAMES):
                                for cam in ALL_CAMERA_KEYS:
                                    if cam in imgs:
                                        buf_images[cam].append(imgs[cam])
                            else:
                                # 카메라 누락 시 이전 프레임 복사 (첫 프레임이면 건너뜀)
                                for cam in ALL_CAMERA_KEYS:
                                    if buf_images[cam]:
                                        buf_images[cam].append(buf_images[cam][-1])

                        n = len(buf_states)
                        if n % (self.fps * 5) == 0:
                            print(f"  [{n} 프레임, {elapsed:.1f}초]")

                        dt = time.perf_counter() - t0
                        sleep = (1.0 / self.fps) - dt
                        if sleep > 0:
                            time.sleep(sleep)

                if cancelled:
                    print(f"에피소드 {ep_idx + 1} 취소. 다시 녹화.")
                else:
                    writer.add_episode(buf_states, buf_actions, buf_eef, buf_images, ep_idx)
                    ep_idx += 1
                    print(f"에피소드 {ep_idx}/{num_episodes} 버퍼 추가")

        print("데이터셋 저장 중 (parquet + video)...")
        writer.finalize()

        print(f"\n{'='*60}")
        print(f"녹화 완료: {output_dir}  ({ep_idx} 에피소드)")
        print(f"{'='*60}")

    def shutdown(self):
        self._running = False
        if hasattr(self, '_executor') and self._executor:
            self._executor.shutdown()
        if self._node:
            self._node.destroy_node()
        if self._rclpy:
            try:
                self._rclpy.shutdown()
            except Exception:
                pass


def main():
    parser = argparse.ArgumentParser(description="시뮬레이터 VR 텔레옵 데이터 녹화 (LeRobot v3)")
    parser.add_argument("--task", type=str, default=None, help="태스크 설명")
    parser.add_argument("--episodes", "-e", type=int, default=1, help="에피소드 수")
    parser.add_argument("--fps", type=int, default=30, help="녹화 FPS (기본: 30)")
    parser.add_argument("--output", type=str, default=None, help="출력 디렉토리 이름")
    parser.add_argument("--no-camera", action="store_true", help="카메라 녹화 비활성")
    args = parser.parse_args()

    if args.task is None:
        args.task = input("Task 설명: ").strip() or "Demonstration recording"
    if args.output is None:
        args.output = f"sim_rby1_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    output_dir = Path("data") / args.output

    recorder = SimRecorder(fps=args.fps, use_camera=not args.no_camera)

    def sighandler(sig, frame):
        print("\n중단됨")
        recorder.shutdown()
        sys.exit(0)
    signal.signal(signal.SIGINT, sighandler)

    try:
        recorder.setup()

        print("ROS2 토픽 수신 대기...")
        for _ in range(50):
            time.sleep(0.1)
            with recorder._lock:
                if recorder._joint_state:
                    break

        with recorder._lock:
            if recorder._joint_state:
                print(f"✓ joint_states 수신 ({len(recorder._joint_state)}개)")
            else:
                print("⚠ joint_states 미수신 — sim_launch.py 실행 확인")
            if recorder.use_camera:
                if recorder._images:
                    print(f"✓ 카메라: {list(recorder._images.keys())}")
                else:
                    print("⚠ 카메라 미수신")

        recorder.record_episodes(output_dir, args.task, args.episodes)
    finally:
        recorder.shutdown()


if __name__ == "__main__":
    main()
