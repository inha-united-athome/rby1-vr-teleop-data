English | [한국어](README_ko.md)

# RBY1 VR Teleoperation & Data Collection

An integrated package for VR teleoperation + MuJoCo simulation + LeRobot-format data collection with the RBY1 robot.

### Real Robot Data Collection (Open the Door)
![Real Robot Data Collection](assets/images/real_data_collection.png)

### MuJoCo Sim Data Collection (Drawer Pull)
![Sim Data Collection](assets/images/sim_data_collection.png)

## Branches

| Branch | Description |
|--------|-------------|
| `main` | Data collection — VR teleop, sim recording, real robot recording |
| `feature/training` | Training — openpi Pi05 LoRA fine-tuning config, dataset merging/augmentation, normalization stats |
| `feature/inference` | Inference — Trained model inference in MuJoCo sim environment (joint-space) |
| `feature/dataset` | Datasets — LeRobot v3 format raw + mirror-augmented data (git-lfs) |

---

## Datasets (`feature/dataset` branch)

### Overview

| Dataset | Episodes | Frames | Size | Description |
|---------|----------|--------|------|-------------|
| `door_merged` | 82 | 19,871 | 57M | Door opening raw (real robot teleop) |
| `door_augmented` | 164 | 39,742 | 133M | Door opening + L/R mirror augmentation |
| `a0315_merged` | 163 | 20,008 | 222M | Multi-task raw (4 tasks) |
| `a0315_augmented` | 326 | 40,016 | 413M | Multi-task + L/R mirror augmentation |
| `a0315_drawer_only` | 70 | 14,458 | 56M | Drawer tasks only (extracted) |
| `a0315_drawer_augmented` | 140 | 28,916 | 140M | Drawer + L/R mirror augmentation |

### Task Composition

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

### Data Format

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

### Mirror Augmentation

L/R symmetric augmentation via `augment_rby1_mirror.py`:
- **State/Action**: R_arm(7) ↔ L_arm(7) swap, R_grip ↔ L_grip swap, negate joints 1,2,4,6 (Y/Z axis symmetry)
- **Video**: Horizontal flip (hflip) + left_wrist ↔ right_wrist camera swap
- **Verification**: `mirror(mirror(x)) == x` (involution) passed

### Dataset Relationship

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

---

## Structure (main)

```
├── record_rby1_standalone.py   # Real robot LeRobot data recorder (master-arm teleop)
├── robot.xml                   # Robot MuJoCo model for VLA inference (camera-modified)
├── integration/                # VR ↔ MuJoCo sim bridge
│   ├── sim_vr_teleop.py        # VR controller → Jacobian IK → ROS2 publish
│   ├── sim_recorder.py         # Sim data recording in LeRobot v3 format
│   └── config.py               # Configuration file
└── mujoco_sim/                 # MuJoCo simulation (modified rby1-mujoco-ros2)
    ├── run_simul.sh            # Sim launch script
    ├── scripts/
    │   └── sim_launch.py       # MuJoCo sim + ROS2 (gravity-compensated impedance control)
    └── models/mujoco/          # MuJoCo XML + mesh assets
        ├── home_rby1.xml       # Main scene (home environment)
        ├── model_act.xml       # Actuator definitions (motor impedance)
        ├── rby1_v1.1_sensors.xml  # Robot model + sensors + cameras
        └── obj_assets/         # YCB objects + furniture meshes
```

## Key Features

### MuJoCo Simulation
- **Gravity-compensated impedance control**: Same as real robot firmware — `τ = gravity_comp + kp*(target-q) - kv*qdot`
- **Physical realism**: Newton solver, elliptic cone, noslip, YCB collision meshes
- **3 cameras**: head_cam, right_hand_cam, left_hand_cam (matching real RealSense placement)

### VR Teleoperation
- Meta Quest VR controller → Jacobian IK → sim robot control
- 1:1 scale mapping, gripper trigger control
- ROS2-based communication

### Data Collection
- **Real robot**: `record_rby1_standalone.py` (master-arm teleop, RealSense cameras)
- **Simulation**: `sim_recorder.py` (MuJoCo rendered cameras)
- LeRobot v3 format (parquet + video)

## Quick Start

### MuJoCo Simulation + VR
```bash
# Start simulation
cd mujoco_sim
bash run_simul.sh --teleop vr --envs home

# VR teleop (separate terminal)
cd integration
python sim_vr_teleop.py

# Data recording (separate terminal)
cd integration
python sim_recorder.py --task "pick up the apple"
```

### Real Robot Recording
```bash
python record_rby1_standalone.py \
    --address 192.168.30.1:50051 \
    --teleop \
    --mode impedance \
    --episodes 10 \
    --task "pick up the red block"
```

## Dependencies
- MuJoCo 3.5.0
- ROS2 Humble
- Python 3.10
- rby1-sdk
- lerobot

## Data Format

LeRobot v3 format (parquet + MP4 video):
- **State/Action**: 16-dim `[right_arm(7) + right_grip(1) + left_arm(7) + left_grip(1)]`
- **Cameras**: `cam_high` (head), `cam_left_wrist`, `cam_right_wrist` — 640×480 → 224×224 center crop
- **Gripper**: [0, 1] normalized (0=open, 1=close)

> ⚠ **Gripper torque conversion**: sim_recorder.py converts MuJoCo gripper torques to [0,1].
> `R_close = (50 - R_torque) / 150`, `L_close = (L_torque + 50) / 150`
