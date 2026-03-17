English | [한국어](README_ko.md)

# RBY1 Datasets — LeRobot v3

LeRobot v3 format datasets for RBY1 robot manipulation tasks (raw + L/R mirror-augmented).

> 📌 See [`main`](../../tree/main) for data collection, [`feature/training`](../../tree/feature/training) for training, [`feature/inference`](../../tree/feature/inference) for inference.

## Overview

| Dataset | Episodes | Frames | Size | Description |
|---------|----------|--------|------|-------------|
| `door_merged` | 82 | 19,871 | 57M | Door opening raw (real robot teleop) |
| `door_augmented` | 164 | 39,742 | 133M | Door opening + L/R mirror augmentation |
| `a0315_merged` | 163 | 20,008 | 222M | Multi-task raw (4 tasks) |
| `a0315_augmented` | 326 | 40,016 | 413M | Multi-task + L/R mirror augmentation |
| `a0315_drawer_only` | 70 | 14,458 | 56M | Drawer tasks only (extracted) |
| `a0315_drawer_augmented` | 140 | 28,916 | 140M | Drawer + L/R mirror augmentation |

## Task Composition

**door_merged / door_augmented**
| Task | Episodes | Source |
|------|----------|--------|
| Open the door | 82 | Real robot teleop |

**a0315_merged / a0315_augmented**
| Task | Episodes | Source |
|------|----------|--------|
| Open the door | 51 | Real robot teleop |
| Open the drawer | 50 | MuJoCo simulation |
| Pull the dishwasher rack out | 42 | Real robot teleop |
| Open the middle drawer of the cabinet | 20 | MuJoCo simulation |

**a0315_drawer_only / a0315_drawer_augmented**
| Task | Episodes | Source |
|------|----------|--------|
| Open the drawer | 50 | MuJoCo simulation |
| Open the middle drawer of the cabinet | 20 | MuJoCo simulation |

## Data Format

LeRobot v3 format (parquet + MP4 video):

```
dataset/
├── data/chunk-000/file-000.parquet    # state, action, episode_index, frame_index
├── meta/
│   ├── info.json                      # Metadata
│   ├── tasks.parquet                  # Task list
│   └── episodes/chunk-000/*.parquet   # Episode metadata
├── videos/
│   ├── observation.images.cam_high/         # Head camera (640×480)
│   ├── observation.images.cam_left_wrist/   # Left wrist camera
│   ├── observation.images.cam_right_wrist/  # Right wrist camera
│   ├── observation.images.cam_high_224/     # 224×224 center crop
│   ├── observation.images.cam_left_wrist_224/
│   └── observation.images.cam_right_wrist_224/
└── norm_stats.json                    # Normalization stats (mean, std, q01, q99)
```

- **State/Action**: 16-dim `[R_arm(7) | L_arm(7) | R_grip(1) | L_grip(1)]`
- **Cameras**: 3 cameras × 2 resolutions (raw 640×480 + 224×224 center crop)
- **Gripper**: `[0, 1]` normalized (0=open, 1=close)

## Mirror Augmentation

L/R symmetric augmentation via `augment_rby1_mirror.py`:
- **State/Action**: R_arm(7) ↔ L_arm(7) swap, R_grip ↔ L_grip swap, negate joints 1,2,4,6 (Y/Z axis symmetry)
- **Video**: Horizontal flip (hflip) + left_wrist ↔ right_wrist camera swap
- **Verification**: `mirror(mirror(x)) == x` (involution) passed

## Dataset Relationship

```
Real robot teleop data    MuJoCo sim data
         │                      │
         ▼                      ▼
    merge_door_datasets.py  merge_datasets_a0315.py  merge_drawer_only.py
         │                      │                         │
         ▼                      ▼                         ▼
    door_merged (82)     a0315_merged (163)     a0315_drawer_only (70)
         │                      │                         │
         ├── augment_rby1_mirror.py ──────────────────────┤
         ▼                      ▼                         ▼
    door_augmented (164) a0315_augmented (326)  a0315_drawer_augmented (140)
```
