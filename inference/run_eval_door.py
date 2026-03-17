#!/usr/bin/env python3
"""
Grid evaluation for door opening task.

Runs N episodes with optional randomization, then creates:
  - Per-episode videos
  - NxN grid video with color-coded borders (green=SUCCESS, red=FAIL)
  - Summary image with success rates

Usage:
  # Start server first, then:
  python3 run_eval_door.py --output-dir /home/user/vr_ws/eval_door
"""

import argparse
import math
import os
import random
import subprocess
import sys

import cv2
import numpy as np


class FFmpegWriter:
    def __init__(self, path, fps, width, height):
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
            stderr=subprocess.DEVNULL,
        )

    def write(self, frame):
        self.proc.stdin.write(frame.tobytes())

    def release(self):
        self.proc.stdin.close()
        self.proc.wait()


PYTHON = "/home/user/molmo_ws/venv/bin/python"
INFER_SCRIPT = "/home/user/vr_ws/rby1-mujoco-ros2/scripts/infer_door.py"
SCENE = "/home/user/vr_ws/rby1-mujoco-ros2/models/mujoco/door_test.xml"
OUTPUT_DIR = "/home/user/vr_ws/eval_door"

HOST = "localhost"
PORT = 8000
MAX_STEPS = 500
STRIDE = 2
SEED = 42
EPISODES = 25
GRID_COLS = 5

PROMPTS = [
    "Open the door",
]

CONDITIONS = [
    {
        "name": "fixed_position",
        "desc": "Fixed door position",
        "randomize": False,
        "prompts": PROMPTS,
    },
    {
        "name": "random_position",
        "desc": "Random door position",
        "randomize": True,
        "prompts": PROMPTS,
    },
    {
        "name": "right_hinge",
        "desc": "Right hinge, randomized",
        "randomize": True,
        "hinge": "right",
        "prompts": PROMPTS,
    },
    {
        "name": "left_hinge",
        "desc": "Left hinge, randomized",
        "randomize": True,
        "hinge": "left",
        "prompts": PROMPTS,
    },
]


def run_condition(cond, output_dir, seed=SEED, hinge="both"):
    """Run EPISODES episodes for a given condition."""
    cond_dir = os.path.join(output_dir, cond["name"])
    os.makedirs(cond_dir, exist_ok=True)

    rng = random.Random(seed)
    results = []

    for ep in range(EPISODES):
        prompt = rng.choice(cond["prompts"])
        video_path = os.path.join(cond_dir, f"ep{ep:02d}.mp4")
        ep_seed = seed + ep

        cmd = [
            PYTHON, INFER_SCRIPT,
            "--scene", SCENE,
            "--host", HOST,
            "--port", str(PORT),
            "--prompt", prompt,
            "--max_steps", str(MAX_STEPS),
            "--video", video_path,
            "--episodes", "1",
            "--stride", str(STRIDE),
            "--seed", str(ep_seed),
        ]
        if cond["randomize"]:
            cmd.append("--randomize")
        cond_hinge = cond.get("hinge", hinge)
        cmd.extend(["--hinge", cond_hinge])

        print(f"\n{'='*70}")
        print(f"[{cond['name']}] Episode {ep+1}/{EPISODES}")
        print(f"  Prompt: {prompt}")
        print(f"  Randomize: {cond['randomize']}")
        print(f"  Seed: {ep_seed}")
        print(f"{'='*70}")

        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        stdout = proc.stdout or ""

        success = "SUCCESS" in stdout

        # Parse final door angle from output
        final_angle = 0.0
        for line in reversed(stdout.split("\n")):
            if "Door final angle:" in line:
                try:
                    final_angle = float(line.split("(")[1].split("rad")[0].strip())
                except (IndexError, ValueError):
                    pass
                break

        outcome = "SUCCESS" if success else "FAIL"
        results.append({
            "ep": ep,
            "prompt": prompt,
            "success": success,
            "outcome": outcome,
            "final_angle": final_angle,
            "video": video_path,
            "stdout_tail": stdout[-500:] if stdout else "",
        })
        angle_deg = math.degrees(final_angle)
        print(f"  -> {outcome} (door angle: {angle_deg:.1f}°)")

    # Save results summary
    n_success = sum(1 for r in results if r["success"])
    summary_path = os.path.join(cond_dir, "results.txt")
    with open(summary_path, "w") as f:
        f.write(f"Condition: {cond['name']} — {cond['desc']}\n")
        f.write(f"Success: {n_success}/{EPISODES} ({100 * n_success / EPISODES:.0f}%)\n\n")
        for r in results:
            angle_deg = math.degrees(r["final_angle"])
            f.write(f"  Ep {r['ep']}: {r['outcome']} | angle={angle_deg:.1f}° | {r['prompt']}\n")

    print(f"\n[{cond['name']}] Results: {n_success}/{EPISODES} success")
    return results


def make_grid_video(cond_name, results, output_dir, fps=30,
                    grid_cols_override=None, row_labels=None):
    """Create a grid video from episode videos with outcome labels."""
    grid_path = os.path.join(output_dir, f"{cond_name}_grid.mp4")

    caps = []
    for r in results:
        cap = cv2.VideoCapture(r["video"])
        if not cap.isOpened():
            print(f"  WARNING: Cannot open {r['video']}")
        caps.append(cap)

    frame_counts = [int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) for cap in caps]
    max_frames = max(frame_counts) if frame_counts else 0

    if max_frames == 0:
        print(f"  ERROR: No frames found for {cond_name}")
        return

    num_videos = len(results)
    cols = grid_cols_override if grid_cols_override else GRID_COLS
    grid_cols = min(cols, max(1, num_videos))
    grid_rows = max(1, (num_videos + grid_cols - 1) // grid_cols)

    cell_w, cell_h = 320, 180
    label_w = 40 if row_labels else 0  # left margin for row labels
    grid_w, grid_h = label_w + cell_w * grid_cols, cell_h * grid_rows

    writer = FFmpegWriter(grid_path, fps, grid_w, grid_h)

    OUTCOME_COLORS = {
        "SUCCESS": (0, 255, 0),
        "FAIL": (0, 0, 255),
    }

    for frame_idx in range(max_frames):
        grid = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)

        for i, (cap, r) in enumerate(zip(caps, results)):
            row, col = i // grid_cols, i % grid_cols
            y0, x0 = row * cell_h, label_w + col * cell_w
            outcome = r.get("outcome", "FAIL")
            border_color = OUTCOME_COLORS.get(outcome, (0, 0, 255))

            ret, frame = cap.read()
            if ret and frame is not None:
                cell = cv2.resize(frame, (cell_w, cell_h))
            else:
                cell = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)

            # Top label bar
            overlay = cell.copy()
            cv2.rectangle(overlay, (0, 0), (cell_w, 22), (0, 0, 0), -1)
            cell = cv2.addWeighted(overlay, 0.6, cell, 0.4, 0)

            angle_deg = math.degrees(r.get("final_angle", 0))
            label = f"Ep{r['ep']+1} | {angle_deg:.0f}deg"
            cv2.putText(cell, label, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)

            # Colored border
            cv2.rectangle(cell, (0, 0), (cell_w - 1, cell_h - 1), border_color, 2)

            # Show outcome in last frames
            frames_left = frame_counts[i] - frame_idx
            if frames_left <= 60 or frame_idx >= frame_counts[i] - 1:
                out_label = outcome
                text_size = cv2.getTextSize(out_label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                tx = (cell_w - text_size[0]) // 2
                ty = cell_h // 2 + text_size[1] // 2
                cv2.rectangle(cell, (tx - 4, ty - text_size[1] - 4),
                              (tx + text_size[0] + 4, ty + 4), (0, 0, 0), -1)
                cv2.putText(cell, out_label, (tx, ty),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, border_color, 2)

            grid[y0:y0 + cell_h, x0:x0 + cell_w] = cell

        # Row labels in left margin
        if row_labels:
            for ri, rl in enumerate(row_labels):
                ry = ri * cell_h + cell_h // 2 + 4
                cv2.putText(grid, rl, (2, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1)

        for j in range(1, grid_cols):
            cv2.line(grid, (label_w + j * cell_w, 0), (label_w + j * cell_w, grid_h), (80, 80, 80), 1)
        for j in range(1, grid_rows):
            cv2.line(grid, (0, j * cell_h), (grid_w, j * cell_h), (80, 80, 80), 1)

        writer.write(grid)

    writer.release()
    for cap in caps:
        cap.release()

    n_success = sum(1 for r in results if r.get("outcome") == "SUCCESS")
    n_fail = len(results) - n_success
    print(f"  Grid video: {grid_path} ({max_frames} frames)")
    print(f"    SUCCESS: {n_success}  FAIL: {n_fail}")
    return grid_path


def make_summary_image(all_results, output_dir, label="Door LoRA"):
    """Create a summary PNG with success rates for all conditions."""
    img_h, img_w = 300, 900
    img = np.ones((img_h, img_w, 3), dtype=np.uint8) * 255

    cv2.putText(img, f"Door Evaluation — {label}",
                (30, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)

    cv2.circle(img, (650, 30), 8, (0, 180, 0), -1)
    cv2.putText(img, "SUCCESS", (665, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    cv2.circle(img, (750, 30), 8, (0, 0, 200), -1)
    cv2.putText(img, "FAIL", (765, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    cv2.line(img, (30, 50), (870, 50), (0, 0, 0), 1)

    COLORS = {"SUCCESS": (0, 180, 0), "FAIL": (0, 0, 200)}

    y = 80
    for cond_name, results in all_results.items():
        n_success = sum(1 for r in results if r.get("outcome") == "SUCCESS")
        n_fail = len(results) - n_success
        pct = 100 * n_success / len(results)

        cond = next((c for c in CONDITIONS if c["name"] == cond_name), None)
        desc = cond["desc"] if cond else cond_name
        cv2.putText(img, f"{cond_name}: {desc}",
                    (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        y += 22

        # Stacked bar
        bar_x, bar_y = 50, y
        bar_w, bar_h = 400, 22
        cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (220, 220, 220), -1)
        x = bar_x
        for count, color in [(n_success, COLORS["SUCCESS"]), (n_fail, COLORS["FAIL"])]:
            w = int(bar_w * count / len(results))
            if w > 0:
                cv2.rectangle(img, (x, bar_y), (x + w, bar_y + bar_h), color, -1)
                x += w
        cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (0, 0, 0), 1)

        summary_label = f"{n_success}S / {n_fail}F  ({pct:.0f}%)"
        cv2.putText(img, summary_label, (bar_x + bar_w + 10, bar_y + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)

        # Dot grid
        dot_cols = min(GRID_COLS, max(1, len(results)))
        dot_gap_x = 32
        dot_gap_y = 28
        dot_x0 = 560
        dot_y0 = bar_y + 4
        for i, r in enumerate(results):
            dot_row, dot_col = divmod(i, dot_cols)
            dot_x = dot_x0 + dot_col * dot_gap_x
            dot_y = dot_y0 + dot_row * dot_gap_y
            outcome = r.get("outcome", "FAIL")
            c = COLORS.get(outcome, COLORS["FAIL"])
            cv2.circle(img, (dot_x + 9, dot_y + 9), 9, c, -1)
            cv2.putText(img, str(i + 1), (dot_x + 3, dot_y + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1)

        y += 100

    summary_path = os.path.join(output_dir, "door_eval_summary.png")
    cv2.imwrite(summary_path, img)
    print(f"\nSummary image: {summary_path}")
    return summary_path


def _parse_grid_only_results(cond_dir, seed, prompts):
    """Parse results from existing results.txt for --grid-only mode."""
    results_file = os.path.join(cond_dir, "results.txt")
    results = []
    rng = random.Random(seed)
    with open(results_file) as f:
        content = f.read()
    for ep in range(EPISODES):
        prompt = rng.choice(prompts)
        video_path = os.path.join(cond_dir, f"ep{ep:02d}.mp4")
        line_match = [l for l in content.split("\n") if f"Ep {ep}:" in l]
        outcome = "FAIL"
        final_angle = 0.0
        if line_match:
            line = line_match[0]
            if "SUCCESS" in line:
                outcome = "SUCCESS"
            if "angle=" in line:
                try:
                    final_angle = math.radians(float(line.split("angle=")[1].split("°")[0]))
                except (IndexError, ValueError):
                    pass
        results.append({
            "ep": ep,
            "prompt": prompt,
            "success": outcome == "SUCCESS",
            "outcome": outcome,
            "final_angle": final_angle,
            "video": video_path,
        })
    return results


def main():
    global OUTPUT_DIR, EPISODES, PORT, GRID_COLS

    parser = argparse.ArgumentParser(description="Grid evaluation for door opening")
    parser.add_argument("--conditions", nargs="*", default=None,
                        help="Run specific conditions. Default: all")
    parser.add_argument("--grid-only", action="store_true",
                        help="Skip inference, only generate grid videos from existing results")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--label", type=str, default="")
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--grid-cols", type=int, default=0,
                        help="Grid columns (0=auto from episodes)")
    parser.add_argument("--hinge", type=str, default="both",
                        choices=["right", "left", "both", "both-split"],
                        help="Hinge side: right/left/both/both-split (default: both)")
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()

    OUTPUT_DIR = args.output_dir
    EPISODES = args.episodes
    PORT = args.port
    GRID_COLS = args.grid_cols if args.grid_cols > 0 else int(math.ceil(math.sqrt(EPISODES)))
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --- both-split mode: run right N + left N, combined 5x(2N/5) grid ---
    if args.hinge == "both-split":
        all_results = {}
        for side in ("right", "left"):
            cond = {
                "name": f"{side}_hinge",
                "desc": f"{side.capitalize()} hinge, randomized",
                "randomize": True,
                "hinge": side,
                "prompts": PROMPTS,
            }
            if args.grid_only:
                cond_dir = os.path.join(OUTPUT_DIR, cond["name"])
                results_file = os.path.join(cond_dir, "results.txt")
                if not os.path.exists(results_file):
                    print(f"Skipping {cond['name']} — no results.txt found")
                    continue
                results = _parse_grid_only_results(cond_dir, args.seed, cond["prompts"])
            else:
                results = run_condition(cond, OUTPUT_DIR, seed=args.seed, hinge=side)
            all_results[cond["name"]] = results

        # Build combined grid: right rows on top, left rows on bottom
        if "right_hinge" in all_results and "left_hinge" in all_results:
            right_res = all_results["right_hinge"]
            left_res = all_results["left_hinge"]
            combined = right_res + left_res
            n_right_rows = max(1, (len(right_res) + GRID_COLS - 1) // GRID_COLS)
            n_left_rows = max(1, (len(left_res) + GRID_COLS - 1) // GRID_COLS)
            row_labels = ["R"] * n_right_rows + ["L"] * n_left_rows
            print(f"\nCreating {GRID_COLS}x{n_right_rows + n_left_rows} combined grid...")
            make_grid_video("combined", combined, OUTPUT_DIR,
                            grid_cols_override=GRID_COLS, row_labels=row_labels)

        if all_results:
            make_summary_image(all_results, OUTPUT_DIR, label=args.label or "Door LoRA")

        print("\n" + "=" * 70)
        print("  DOOR EVALUATION COMPLETE")
        print("=" * 70)
        total_s = total_n = 0
        for name, results in all_results.items():
            n = sum(1 for r in results if r["success"])
            total_s += n
            total_n += len(results)
            print(f"  {name}: {n}/{len(results)} ({100 * n / len(results):.0f}%)")
        if total_n:
            print(f"  combined: {total_s}/{total_n} ({100 * total_s / total_n:.0f}%)")
        print(f"\n  Output: {OUTPUT_DIR}")
        print("=" * 70)
        return

    # --- Standard mode ---
    conds = CONDITIONS
    if args.conditions:
        conds = [c for c in CONDITIONS if c["name"] in args.conditions]

    all_results = {}

    for cond in conds:
        if args.grid_only:
            cond_dir = os.path.join(OUTPUT_DIR, cond["name"])
            results_file = os.path.join(cond_dir, "results.txt")
            if not os.path.exists(results_file):
                print(f"Skipping {cond['name']} — no results.txt found")
                continue
            results = _parse_grid_only_results(cond_dir, args.seed, cond["prompts"])
        else:
            results = run_condition(cond, OUTPUT_DIR, seed=args.seed, hinge=args.hinge)

        all_results[cond["name"]] = results

        grid_rows = max(1, (len(results) + GRID_COLS - 1) // GRID_COLS)
        print(f"\nCreating {GRID_COLS}x{grid_rows} grid video for {cond['name']}...")
        make_grid_video(cond["name"], results, OUTPUT_DIR)

    if all_results:
        make_summary_image(all_results, OUTPUT_DIR, label=args.label or "Door LoRA")

    print("\n" + "=" * 70)
    print("  DOOR EVALUATION COMPLETE")
    print("=" * 70)
    for name, results in all_results.items():
        n = sum(1 for r in results if r["success"])
        print(f"  {name}: {n}/{len(results)} ({100 * n / len(results):.0f}%)")
    print(f"\n  Output: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
