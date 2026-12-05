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
| `feature/training` | Training — openpi Pi05 LoRA fine-tuning config, dataset merging, normalization stats |
| `feature/inference` | Inference — Trained model inference in MuJoCo sim environment (joint-space) |
| `feature/dataset` | Datasets — LeRobot v3 original + mirror-augmented data (git-lfs) |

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

## Installation

```bash
git clone https://github.com/inha-united-athome/rby1-vr-teleop-data.git
cd rby1-vr-teleop-data

# ROS 2 Humble provides rclpy, cv_bridge and tf2_ros
source /opt/ros/humble/setup.bash
pip install mujoco==3.5.0 rby1-sdk lerobot hydra-core scipy opencv-python pyarrow pynput
```

VR teleoperation needs a Meta Quest on the same network as the PC (`run_simul.sh --local_ip <PC IP> --quest_ip <Quest IP>`).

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

## License
Code in this repository is released under the [Apache License 2.0](LICENSE).
Robot and object models in `mujoco_sim/models/` are adapted from [rby1-sdk](https://github.com/RainbowRobotics/rby1-sdk) (Apache-2.0), [rby1-mujoco-ros2](https://github.com/inha-united-athome/rby1-mujoco-ros2) and the [YCB object set](https://www.ycbbenchmarks.com/), and keep their original licenses.
