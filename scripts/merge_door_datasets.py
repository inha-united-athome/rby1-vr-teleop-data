#!/usr/bin/env python3
"""
Merge sim 0316 door datasets (4x, 16-dim bimanual) + real 0211 door dataset (8-dim right-only)
into a single LeRobot v3.0 dataset for LoRA training.

Real data handling:
  - 8-dim state/action padded to 16-dim (left arm zeros, left gripper 0)
  - Missing _224 camera videos generated via ffmpeg resize
  - Video codec av1 kept as-is (mixed codecs ok for training)

Sim data handling:
  - Gripper actions converted from MuJoCo torque to [0,1] normalized
  - All episodes from single video file, timestamps computed from frame counts
"""

import os
import json
import shutil
import glob
import subprocess
import numpy as np
import pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

# === Configuration ===
OUT_DIR = "/home/user/vr_ws/door_merged"
FPS = 30
CHUNKS_SIZE = 1000

# Sim datasets that need gripper action conversion
SIM_DATASET_NAMES = {"sim_193417", "sim_202503", "sim_213612", "sim_214415"}

# Real datasets that need 8→16 dim padding
REAL_DATASET_NAMES = {"real_0211"}


def fix_sim_gripper_actions(actions: np.ndarray) -> np.ndarray:
    """Convert sim gripper actions from MuJoCo torque to [0,1] normalized.

    Sim teleop encodes grippers as:
      R: 50 - 150*close  => open=+50, close=-100
      L: -50 + 150*close => open=-50, close=+100

    Invert to get close in [0,1]:
      R_close = (50 - R_torque) / 150
      L_close = (L_torque + 50) / 150
    """
    actions = actions.copy()
    actions[:, 14] = np.clip((50.0 - actions[:, 14]) / 150.0, 0.0, 1.0)
    actions[:, 15] = np.clip((actions[:, 15] + 50.0) / 150.0, 0.0, 1.0)
    return actions


def pad_8_to_16(arr: np.ndarray) -> np.ndarray:
    """Pad 8-dim (right_arm7 + right_grip1) to 16-dim (right_arm7 + left_arm7 + right_grip1 + left_grip1).

    Input layout:  [right_arm(7), right_grip(1)]
    Output layout: [right_arm(7), left_arm(7)=0, right_grip(1), left_grip(1)=0]
    """
    n = arr.shape[0]
    out = np.zeros((n, 16), dtype=np.float32)
    out[:, :7] = arr[:, :7]       # right arm
    # out[:, 7:14] = 0           # left arm (already zeros)
    out[:, 14] = arr[:, 7]        # right gripper
    # out[:, 15] = 0              # left gripper (already zero)
    return out


DATASETS = [
    {
        "name": "sim_193417",
        "path": "/home/user/vr_ws/data/sim_rby1_20260316_193417",
        "task": "Open the door",
    },
    {
        "name": "sim_202503",
        "path": "/home/user/vr_ws/data/sim_rby1_20260316_202503",
        "task": "Open the door",
    },
    {
        "name": "sim_213612",
        "path": "/home/user/vr_ws/data/sim_rby1_20260316_213612",
        "task": "Open the door",
    },
    {
        "name": "sim_214415",
        "path": "/home/user/vr_ws/data/sim_rby1_20260316_214415",
        "task": "Open the door",
    },
    {
        "name": "real_0211",
        "path": "/home/user/vr_ws/rby1_20260211_open_the_door",
        "task": "Open the door",
    },
]

CAMERA_KEYS = [
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
]
CAMERA_224_KEYS = [
    "observation.images.cam_high_224",
    "observation.images.cam_left_wrist_224",
    "observation.images.cam_right_wrist_224",
]
ALL_VIDEO_KEYS = CAMERA_KEYS + CAMERA_224_KEYS

DATA_COLUMNS = [
    "observation.state",
    "action",
    "timestamp",
    "frame_index",
    "episode_index",
    "index",
    "task_index",
]


def generate_224_video(src_path, dst_path):
    """Generate 224x224 center-cropped+resized video from 640x480 source."""
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", src_path,
            "-vf", "crop=min(iw\\,ih):min(iw\\,ih):(iw-min(iw\\,ih))/2:(ih-min(iw\\,ih))/2,scale=224:224",
            "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-an", dst_path,
        ],
        capture_output=True, check=True,
    )


def load_episode_metadata(ds_path):
    """Load episode metadata from either per-episode or single-file format."""
    per_ep = sorted(glob.glob(os.path.join(ds_path, "meta/episodes/chunk-000/episode_*.parquet")))
    if per_ep:
        rows = [pd.read_parquet(f).iloc[0].to_dict() for f in per_ep]
        return pd.DataFrame(rows), "per_episode"

    single = sorted(glob.glob(os.path.join(ds_path, "meta/episodes/chunk-000/file-*.parquet")))
    if single:
        return pd.read_parquet(single[0]), "single_file"

    raise FileNotFoundError(f"No episode metadata found in {ds_path}")


def get_video_duration(video_path):
    """Get video duration in seconds using ffprobe."""
    result = subprocess.run(
        ['ffprobe', '-v', 'error', '-select_streams', 'v:0',
         '-show_entries', 'stream=duration', '-of', 'csv=p=0', video_path],
        capture_output=True, text=True
    )
    return float(result.stdout.strip())


def compute_sim_video_timestamps(data_df, fps):
    """For sim datasets with no video metadata, compute from_timestamp/to_timestamp
    per episode assuming all episodes are concatenated in a single video file."""
    timestamps = []
    cumulative_ts = 0.0
    for ep_idx in sorted(data_df["episode_index"].unique()):
        ep_data = data_df[data_df["episode_index"] == ep_idx]
        length = len(ep_data)
        duration = length / fps
        timestamps.append({
            "episode_index": ep_idx,
            "length": length,
            "from_timestamp": cumulative_ts,
            "to_timestamp": cumulative_ts + duration,
        })
        cumulative_ts += duration
    return timestamps


def main():
    if os.path.exists(OUT_DIR):
        print(f"Removing existing {OUT_DIR}...")
        shutil.rmtree(OUT_DIR)

    os.makedirs(OUT_DIR)

    # Build unique task list
    task_set = []
    task_to_idx = {}
    for ds in DATASETS:
        t = ds["task"]
        if t not in task_to_idx:
            task_to_idx[t] = len(task_set)
            task_set.append(t)

    print(f"Tasks ({len(task_set)}):")
    for i, t in enumerate(task_set):
        print(f"  {i}: {t}")

    # === Phase 1: Copy video files ===
    print("\n=== Phase 1: Copy video files ===")
    video_file_offset = 0
    ds_video_info = []

    for ds in DATASETS:
        name, path = ds["name"], ds["path"]
        has_224 = name not in REAL_DATASET_NAMES

        first_cam = CAMERA_KEYS[0]
        src_vids = sorted(glob.glob(os.path.join(path, f"videos/{first_cam}/chunk-000/*.mp4")))
        n_files = len(src_vids)

        ds_video_info.append({"file_count": n_files, "file_offset": video_file_offset})
        print(f"  {name}: {n_files} video files, offset={video_file_offset}, has_224={has_224}")

        for vk in CAMERA_KEYS:
            src_dir = os.path.join(path, f"videos/{vk}/chunk-000")
            dst_dir = os.path.join(OUT_DIR, f"videos/{vk}/chunk-000")
            os.makedirs(dst_dir, exist_ok=True)

            src_files = sorted(glob.glob(os.path.join(src_dir, "*.mp4")))
            for j, src_f in enumerate(src_files):
                new_idx = video_file_offset + j
                dst_f = os.path.join(dst_dir, f"file-{new_idx:03d}.mp4")
                shutil.copy2(src_f, dst_f)

        if has_224:
            # Sim data already has _224 variants
            for vk_224 in CAMERA_224_KEYS:
                src_dir = os.path.join(path, f"videos/{vk_224}/chunk-000")
                dst_dir = os.path.join(OUT_DIR, f"videos/{vk_224}/chunk-000")
                os.makedirs(dst_dir, exist_ok=True)

                src_files = sorted(glob.glob(os.path.join(src_dir, "*.mp4")))
                for j, src_f in enumerate(src_files):
                    new_idx = video_file_offset + j
                    dst_f = os.path.join(dst_dir, f"file-{new_idx:03d}.mp4")
                    shutil.copy2(src_f, dst_f)
        else:
            # Real data: generate _224 from original camera videos
            print(f"    Generating _224 videos for {name}...")
            for cam_key, cam_224_key in zip(CAMERA_KEYS, CAMERA_224_KEYS):
                src_dir = os.path.join(path, f"videos/{cam_key}/chunk-000")
                dst_dir = os.path.join(OUT_DIR, f"videos/{cam_224_key}/chunk-000")
                os.makedirs(dst_dir, exist_ok=True)

                src_files = sorted(glob.glob(os.path.join(src_dir, "*.mp4")))
                for j, src_f in enumerate(src_files):
                    new_idx = video_file_offset + j
                    dst_f = os.path.join(dst_dir, f"file-{new_idx:03d}.mp4")
                    generate_224_video(src_f, dst_f)
                    print(f"      {cam_224_key} file-{new_idx:03d}.mp4")

        video_file_offset += n_files

    total_video_files = video_file_offset
    print(f"  Total video files per camera: {total_video_files}")

    # === Phase 2+3: Merge data and build episode metadata ===
    print("\n=== Phase 2+3: Merge data + episode metadata ===")
    all_data = []
    episode_rows = []
    merged_ep_idx = 0
    global_frame_idx = 0

    for i, ds in enumerate(DATASETS):
        name, path, task = ds["name"], ds["path"], ds["task"]
        task_idx = task_to_idx[task]
        file_offset = ds_video_info[i]["file_offset"]
        is_sim = name in SIM_DATASET_NAMES
        is_real = name in REAL_DATASET_NAMES

        data_files = sorted(glob.glob(os.path.join(path, "data/chunk-000/*.parquet")))
        data_df = pd.concat([pd.read_parquet(f) for f in data_files], ignore_index=True)

        ep_meta, meta_format = load_episode_metadata(path)
        has_video_cols = any(f"videos/" in str(c) for c in ep_meta.columns)

        if not has_video_cols:
            sim_ts = compute_sim_video_timestamps(data_df, FPS)

        # Pre-compute video durations for validation
        video_durations = {}
        if has_video_cols:
            # Find the cam key used in episode metadata columns
            ep_cam_key = None
            for ck in CAMERA_KEYS:
                if f"videos/{ck}/file_index" in ep_meta.columns:
                    ep_cam_key = ck
                    break
            if ep_cam_key:
                for fi in ep_meta[f"videos/{ep_cam_key}/file_index"].unique():
                    vf = os.path.join(path, f"videos/{ep_cam_key}/chunk-000/file-{int(fi):03d}.mp4")
                    if os.path.exists(vf):
                        video_durations[int(fi)] = get_video_duration(vf)

        n_eps = data_df["episode_index"].nunique()
        skipped_eps = []
        for src_ep_idx in range(n_eps):
            ep_data = data_df[data_df["episode_index"] == src_ep_idx]
            length = len(ep_data)

            # Check if episode should be skipped
            skip = False
            if has_video_cols and ep_cam_key:
                src_row = ep_meta[ep_meta["episode_index"] == src_ep_idx].iloc[0]
                src_fi = int(src_row[f"videos/{ep_cam_key}/file_index"])
                from_ts = float(src_row[f"videos/{ep_cam_key}/from_timestamp"])
                if src_fi in video_durations and from_ts >= video_durations[src_fi] - 0.001:
                    skip = True
            if skip:
                skipped_eps.append(src_ep_idx)
                continue

            # Process state and action data
            ep_data = ep_data.copy()

            if is_real:
                # Pad 8-dim to 16-dim
                ep_states = np.stack(ep_data["observation.state"].values)
                ep_actions = np.stack(ep_data["action"].values)
                ep_states = pad_8_to_16(ep_states)
                ep_actions = pad_8_to_16(ep_actions)
                ep_data["observation.state"] = [row.tolist() for row in ep_states]
                ep_data["action"] = [row.tolist() for row in ep_actions]

            if is_sim:
                # Fix sim gripper actions
                ep_actions = np.stack(ep_data["action"].values)
                ep_actions = fix_sim_gripper_actions(ep_actions)
                ep_data["action"] = [row.tolist() for row in ep_actions]

            # Add data for this episode
            available_cols = [c for c in DATA_COLUMNS if c in ep_data.columns]
            ep_df = ep_data[available_cols].copy()
            ep_df["episode_index"] = merged_ep_idx
            ep_df["index"] = range(global_frame_idx, global_frame_idx + length)
            ep_df["task_index"] = task_idx
            all_data.append(ep_df)

            # Build episode metadata row
            row = {
                "episode_index": merged_ep_idx,
                "tasks": [task],
                "length": length,
                "data/chunk_index": 0,
                "data/file_index": 0,
                "dataset_from_index": global_frame_idx,
                "dataset_to_index": global_frame_idx + length,
            }

            if has_video_cols and ep_cam_key:
                src_row = ep_meta[ep_meta["episode_index"] == src_ep_idx].iloc[0]
                for cam_key in CAMERA_KEYS:
                    # Use the ep_cam_key data for all cameras (they share file_index)
                    col_prefix = f"videos/{cam_key}"
                    if f"{col_prefix}/file_index" in src_row:
                        src_fi = int(src_row[f"{col_prefix}/file_index"])
                        row[f"{col_prefix}/chunk_index"] = 0
                        row[f"{col_prefix}/file_index"] = src_fi + file_offset
                        row[f"{col_prefix}/from_timestamp"] = float(src_row[f"{col_prefix}/from_timestamp"])
                        row[f"{col_prefix}/to_timestamp"] = float(src_row[f"{col_prefix}/to_timestamp"])
                    else:
                        # Fallback: use ep_cam_key data
                        src_fi = int(src_row[f"videos/{ep_cam_key}/file_index"])
                        row[f"{col_prefix}/chunk_index"] = 0
                        row[f"{col_prefix}/file_index"] = src_fi + file_offset
                        row[f"{col_prefix}/from_timestamp"] = float(src_row[f"videos/{ep_cam_key}/from_timestamp"])
                        row[f"{col_prefix}/to_timestamp"] = float(src_row[f"videos/{ep_cam_key}/to_timestamp"])

                # _224 use same timestamps as originals
                for cam_key, cam_224_key in zip(CAMERA_KEYS, CAMERA_224_KEYS):
                    row[f"videos/{cam_224_key}/chunk_index"] = row[f"videos/{cam_key}/chunk_index"]
                    row[f"videos/{cam_224_key}/file_index"] = row[f"videos/{cam_key}/file_index"]
                    row[f"videos/{cam_224_key}/from_timestamp"] = row[f"videos/{cam_key}/from_timestamp"]
                    row[f"videos/{cam_224_key}/to_timestamp"] = row[f"videos/{cam_key}/to_timestamp"]
            else:
                ts_info = sim_ts[src_ep_idx]
                for vk in ALL_VIDEO_KEYS:
                    row[f"videos/{vk}/chunk_index"] = 0
                    row[f"videos/{vk}/file_index"] = file_offset
                    row[f"videos/{vk}/from_timestamp"] = ts_info["from_timestamp"]
                    row[f"videos/{vk}/to_timestamp"] = ts_info["to_timestamp"]

            row["meta/episodes/chunk_index"] = 0
            row["meta/episodes/file_index"] = 0

            episode_rows.append(row)
            merged_ep_idx += 1
            global_frame_idx += length

        actual_added = n_eps - len(skipped_eps)
        if skipped_eps:
            print(f"  {name}: {actual_added}/{n_eps} episodes (skipped {len(skipped_eps)}: src eps {skipped_eps})")
        else:
            print(f"  {name}: {actual_added} episodes (merged idx {merged_ep_idx - actual_added}-{merged_ep_idx - 1})")

    merged_df = pd.concat(all_data, ignore_index=True)
    total_episodes = merged_ep_idx
    total_frames = global_frame_idx
    print(f"  Total: {total_episodes} episodes, {total_frames} frames")

    data_dir = os.path.join(OUT_DIR, "data/chunk-000")
    os.makedirs(data_dir, exist_ok=True)
    merged_df.to_parquet(os.path.join(data_dir, "file-000.parquet"), index=False)

    ep_meta_dir = os.path.join(OUT_DIR, "meta/episodes/chunk-000")
    os.makedirs(ep_meta_dir, exist_ok=True)
    ep_meta_df = pd.DataFrame(episode_rows)
    ep_meta_df.to_parquet(os.path.join(ep_meta_dir, "file-000.parquet"), index=False)

    # === Phase 4: Write tasks.parquet ===
    tasks_df = pd.DataFrame({"task_index": list(range(len(task_set)))}, index=task_set)
    tasks_df.to_parquet(os.path.join(OUT_DIR, "meta/tasks.parquet"))

    # === Phase 5: Write info.json ===
    print("\n=== Phase 5: Write info.json ===")

    def _make_video_feature(h, w, codec="h264"):
        return {
            "dtype": "video",
            "shape": [h, w, 3],
            "names": ["height", "width", "channels"],
            "video_info": {
                "video.fps": 30.0,
                "video.height": h,
                "video.width": w,
                "video.channels": 3,
                "video.codec": codec,
                "video.pix_fmt": "yuv420p",
                "has_audio": False,
            },
        }

    info = {
        "codebase_version": "v3.0",
        "robot_type": "rby1",
        "total_episodes": total_episodes,
        "total_frames": total_frames,
        "total_tasks": len(task_set),
        "chunks_size": CHUNKS_SIZE,
        "data_files_size_in_mb": 0,
        "video_files_size_in_mb": 0,
        "fps": FPS,
        "splits": {"train": f"0:{total_episodes}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [16], "names": None},
            "action": {"dtype": "float32", "shape": [16], "names": None},
            "observation.images.cam_high": _make_video_feature(480, 640, "h264"),
            "observation.images.cam_left_wrist": _make_video_feature(480, 640, "h264"),
            "observation.images.cam_right_wrist": _make_video_feature(480, 640, "h264"),
            "observation.images.cam_high_224": _make_video_feature(224, 224, "h264"),
            "observation.images.cam_left_wrist_224": _make_video_feature(224, 224, "h264"),
            "observation.images.cam_right_wrist_224": _make_video_feature(224, 224, "h264"),
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        },
    }

    with open(os.path.join(OUT_DIR, "meta/info.json"), "w") as f:
        json.dump(info, f, indent=2)

    # === Phase 6: Compute and save norm_stats ===
    print("\n=== Phase 6: Compute norm_stats from data ===")
    states = np.stack(merged_df["observation.state"].values)
    actions = np.stack(merged_df["action"].values)

    def make_stats(arr, label):
        q01 = np.percentile(arr, 1, axis=0).tolist()
        q99 = np.percentile(arr, 99, axis=0).tolist()
        mean = arr.mean(axis=0).tolist()
        std = arr.std(axis=0).tolist()
        print(f"  {label} q01: [{', '.join(f'{v:.4f}' for v in q01)}]")
        print(f"  {label} q99: [{', '.join(f'{v:.4f}' for v in q99)}]")
        return {"mean": mean, "std": std, "q01": q01, "q99": q99}

    norm_stats = {
        "norm_stats": {
            "state": make_stats(states, "state"),
            "actions": make_stats(actions, "actions"),
        }
    }
    norm_stats_path = os.path.join(OUT_DIR, "norm_stats.json")
    with open(norm_stats_path, "w") as f:
        json.dump(norm_stats, f, indent=2)
    print(f"  Saved to: {norm_stats_path}")

    print(f"\nMerge complete!")
    print(f"  Output: {OUT_DIR}")
    print(f"  Episodes: {total_episodes}")
    print(f"  Frames: {total_frames}")
    print(f"  Tasks: {len(task_set)}")
    print(f"  Video files per camera: {total_video_files}")


if __name__ == "__main__":
    main()
