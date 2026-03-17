#!/usr/bin/env python3
"""
RBY1 Left-Right Mirror Augmentation (unified).

For each episode, creates a mirrored copy:
  - State/Action: swap R_arm(7) <-> L_arm(7), swap R_grip <-> L_grip,
                  negate joints 1,2,4,6 per arm (Y/Z axes flip under mirror)
  - Videos: horizontal flip + swap left_wrist <-> right_wrist

State vector layout: [R_arm(7) | L_arm(7) | R_grip(1) | L_grip(1)] = 16 dims

Usage:
  python augment_rby1_mirror.py --src door_merged --out door_augmented
  python augment_rby1_mirror.py --src a0315_merged --out a0315_augmented
"""

import argparse
import os
import json
import shutil
import glob
import subprocess
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed

FPS = 30

# Joints 1,2,4,6 in each 7-joint arm block need negation when mirroring L<->R
# Right arm block (0-6): absolute indices 1,2,4,6
# Left arm block (7-13): absolute indices 8,9,11,13
NEGATE_INDICES = [1, 2, 4, 6, 8, 9, 11, 13]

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


def mirror_vec(vec_list):
    """Mirror a 16-dim bimanual vector: swap L<->R arms+grippers, negate mirror joints.

    Layout: [R_arm(7) | L_arm(7) | R_grip(1) | L_grip(1)]
    """
    arr = np.array(vec_list, dtype=np.float32)
    out = np.empty_like(arr)
    out[:7] = arr[7:14]     # left arm  -> new right arm
    out[7:14] = arr[:7]     # right arm -> new left arm
    out[14] = arr[15]       # left grip  -> new right grip
    out[15] = arr[14]       # right grip -> new left grip
    for idx in NEGATE_INDICES:
        out[idx] = -out[idx]
    return out.tolist()


def hflip_video(src_path, dst_path):
    """Horizontally flip a video using ffmpeg."""
    cmd = [
        "ffmpeg", "-y", "-i", src_path,
        "-vf", "hflip",
        "-c:v", "libx264", "-crf", "18", "-preset", "fast",
        "-an", dst_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  ERROR flipping {src_path}: {result.stderr[-200:]}")
        return False
    return True


def process_video_file(src_path, dst_path):
    """Worker function for parallel video processing."""
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    return hflip_video(src_path, dst_path), src_path


def main():
    parser = argparse.ArgumentParser(description="RBY1 Left-Right Mirror Augmentation")
    parser.add_argument("--src", required=True, help="Source dataset directory")
    parser.add_argument("--out", required=True, help="Output augmented dataset directory")
    parser.add_argument("--workers", type=int, default=4, help="Parallel video workers")
    args = parser.parse_args()

    src_dir = os.path.abspath(args.src)
    out_dir = os.path.abspath(args.out)

    print("=== RBY1 Left-Right Mirror Augmentation ===")
    print(f"  Source: {src_dir}")
    print(f"  Output: {out_dir}")

    with open(os.path.join(src_dir, "meta/info.json")) as f:
        info = json.load(f)

    orig_episodes = info["total_episodes"]
    orig_frames = info["total_frames"]
    print(f"  Episodes: {orig_episodes}, Frames: {orig_frames}")

    # Load data
    data_files = sorted(glob.glob(os.path.join(src_dir, "data/chunk-000/*.parquet")))
    data_df = pd.concat([pd.read_parquet(f) for f in data_files], ignore_index=True)

    # Verify state vector is 16-dim
    sample = np.array(data_df["observation.state"].iloc[0])
    assert sample.shape == (16,), f"Expected 16-dim state, got {sample.shape}"

    # Load episode metadata
    ep_meta_files = sorted(glob.glob(os.path.join(src_dir, "meta/episodes/chunk-000/*.parquet")))
    ep_meta = pd.concat([pd.read_parquet(f) for f in ep_meta_files], ignore_index=True)

    # === Step 1: Copy original dataset ===
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)

    print(f"\nStep 1/6: Copying original dataset...")
    shutil.copytree(src_dir, out_dir)

    # === Step 2: Mirror state/action data ===
    print("Step 2/6: Mirroring state/action data...")
    aug_rows = []
    new_ep_idx = orig_episodes
    new_global_idx = orig_frames

    for src_ep in range(orig_episodes):
        ep_data = data_df[data_df["episode_index"] == src_ep].copy()
        length = len(ep_data)

        ep_data["observation.state"] = ep_data["observation.state"].apply(mirror_vec)
        ep_data["action"] = ep_data["action"].apply(mirror_vec)

        ep_data["episode_index"] = new_ep_idx
        ep_data["index"] = range(new_global_idx, new_global_idx + length)
        ep_data["frame_index"] = range(length)

        aug_rows.append(ep_data)
        new_ep_idx += 1
        new_global_idx += length

    aug_df = pd.concat(aug_rows, ignore_index=True)
    total_episodes = new_ep_idx
    total_frames = new_global_idx
    print(f"  {orig_episodes} -> {total_episodes} episodes, {orig_frames} -> {total_frames} frames")

    combined_df = pd.concat([data_df, aug_df], ignore_index=True)
    out_data_dir = os.path.join(out_dir, "data/chunk-000")
    combined_df.to_parquet(os.path.join(out_data_dir, "file-000.parquet"), index=False)

    # === Step 3: Process videos (hflip + swap wrist cameras) ===
    print("Step 3/6: Processing videos (hflip + wrist swap)...")

    video_tasks = []
    for vk in ALL_VIDEO_KEYS:
        fi_col = f"videos/{vk}/file_index"
        if fi_col not in ep_meta.columns:
            continue
        unique_fis = ep_meta[fi_col].unique()

        for fi in sorted(unique_fis):
            fi = int(fi)
            src_file = os.path.join(src_dir, f"videos/{vk}/chunk-000/file-{fi:03d}.mp4")
            if not os.path.exists(src_file):
                print(f"  WARNING: missing {src_file}")
                continue

            if "left_wrist" in vk:
                dst_vk = vk.replace("left_wrist", "right_wrist")
            elif "right_wrist" in vk:
                dst_vk = vk.replace("right_wrist", "left_wrist")
            else:
                dst_vk = vk

            new_fi = fi + 1000
            dst_file = os.path.join(out_dir, f"videos/{dst_vk}/chunk-000/file-{new_fi:03d}.mp4")
            video_tasks.append((src_file, dst_file))

    print(f"  {len(video_tasks)} video files to process...")

    completed = 0
    failed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(process_video_file, src, dst): (src, dst)
            for src, dst in video_tasks
        }
        for future in as_completed(futures):
            success, path = future.result()
            completed += 1
            if not success:
                failed += 1
            if completed % 10 == 0 or completed == len(video_tasks):
                print(f"  Video progress: {completed}/{len(video_tasks)} (failed: {failed})")

    # === Step 4: Build augmented episode metadata ===
    print("Step 4/6: Building augmented episode metadata...")
    aug_ep_rows = []
    new_global_idx_counter = orig_frames

    for src_ep in range(orig_episodes):
        src_row = ep_meta[ep_meta["episode_index"] == src_ep].iloc[0].to_dict()
        new_row = src_row.copy()
        new_row["episode_index"] = orig_episodes + src_ep

        length = int(src_row["length"])
        new_row["dataset_from_index"] = new_global_idx_counter
        new_row["dataset_to_index"] = new_global_idx_counter + length
        new_global_idx_counter += length

        for vk in ALL_VIDEO_KEYS:
            fi_col = f"videos/{vk}/file_index"
            if fi_col not in src_row:
                continue
            orig_fi = int(src_row[fi_col])
            new_fi = orig_fi + 1000

            if "left_wrist" in vk:
                dst_vk = vk.replace("left_wrist", "right_wrist")
            elif "right_wrist" in vk:
                dst_vk = vk.replace("right_wrist", "left_wrist")
            else:
                dst_vk = vk

            new_row[f"videos/{dst_vk}/chunk_index"] = 0
            new_row[f"videos/{dst_vk}/file_index"] = new_fi
            new_row[f"videos/{dst_vk}/from_timestamp"] = src_row[f"videos/{vk}/from_timestamp"]
            new_row[f"videos/{dst_vk}/to_timestamp"] = src_row[f"videos/{vk}/to_timestamp"]

        aug_ep_rows.append(new_row)

    aug_ep_df = pd.DataFrame(aug_ep_rows)
    combined_ep_df = pd.concat([ep_meta, aug_ep_df], ignore_index=True)

    ep_meta_dir = os.path.join(out_dir, "meta/episodes/chunk-000")
    combined_ep_df.to_parquet(os.path.join(ep_meta_dir, "file-000.parquet"), index=False)

    # === Step 5: Update info.json ===
    print("Step 5/6: Updating info.json...")
    info["total_episodes"] = total_episodes
    info["total_frames"] = total_frames
    info["splits"] = {"train": f"0:{total_episodes}"}

    with open(os.path.join(out_dir, "meta/info.json"), "w") as f:
        json.dump(info, f, indent=2)

    # === Step 6: Recompute norm_stats ===
    print("Step 6/6: Recomputing norm_stats...")
    states = np.stack(combined_df["observation.state"].values)
    actions = np.stack(combined_df["action"].values)

    def make_stats(arr, label):
        q01 = np.percentile(arr, 1, axis=0).tolist()
        q99 = np.percentile(arr, 99, axis=0).tolist()
        mean = arr.mean(axis=0).tolist()
        std = arr.std(axis=0).tolist()
        print(f"  {label} mean: [{', '.join(f'{v:.4f}' for v in mean[:4])}...]")
        return {"mean": mean, "std": std, "q01": q01, "q99": q99}

    norm_stats = {
        "norm_stats": {
            "state": make_stats(states, "state"),
            "actions": make_stats(actions, "actions"),
        }
    }
    with open(os.path.join(out_dir, "norm_stats.json"), "w") as f:
        json.dump(norm_stats, f, indent=2)

    print(f"\n=== Augmentation Complete ===")
    print(f"  Output: {out_dir}")
    print(f"  {orig_episodes} -> {total_episodes} episodes (2x)")
    print(f"  {orig_frames} -> {total_frames} frames (2x)")


if __name__ == "__main__":
    main()
