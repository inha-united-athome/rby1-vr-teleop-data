English | [한국어](README_ko.md)

# RBY1 Inference — MuJoCo Simulation

Inference testing of trained Pi05 LoRA models in MuJoCo simulation environment.

### Drawer Pull — Success Episode (stride=3, 20K checkpoint)
![Inference Success](assets/images/inference_drawer_success.png)

> 📌 See [`main`](../../tree/main) branch for data collection, [`feature/training`](../../tree/feature/training) branch for training configuration.

## Branches

| Branch | Description |
|--------|-------------|
| [`main`](../../tree/main) | Data collection — VR teleop, sim recording, real robot recording |
| [`feature/training`](../../tree/feature/training) | Training — openpi Pi05 LoRA training config, dataset merging, normalization stats |
| **`feature/inference`** | **Inference — Trained model inference in MuJoCo sim environment (joint-space)** |
| [`feature/dataset`](../../tree/feature/dataset) | Datasets — LeRobot v3 original + mirror-augmented data (git-lfs) |

## Structure

```
inference/
├── infer_door.py               # Door-opening inference client (WebSocket)
├── run_eval_door.py            # Grid evaluation (NxN video, color-coded borders)
└── run_eval_door.sh            # Automated eval pipeline (server start → eval → cleanup)
mujoco_sim/
├── scripts/
│   ├── sim_launch.py           # MuJoCo sim + ROS2 (existing)
│   └── infer_joint.py          # Drawer joint-space inference client
└── models/mujoco/
    ├── drawer_test.xml         # Drawer pull task scene
    ├── home_rby1.xml           # Home environment scene (existing)
    └── ...
```

## infer_joint.py

Sends observations (images + joint states) to the openpi policy server via HTTP and controls the MuJoCo sim with the returned actions.

### Key Features
- **Joint-space impedance control**: `τ = kp*(target-q) - kv*qdot` (IMP_KP=50, IMP_KV=10)
- **Multi-episode evaluation**: `--episodes N` for N consecutive runs
- **Environment randomization**: `--randomize` for randomized object positions
- **Action stride**: `--stride K` applies every K-th action (skip intermediate)
- **Success detection**: `SUCCESS_THRESHOLD`-based auto detection + early termination
- **Video recording**: `--video output.mp4`

### Parameters

| Argument | Default | Description |
|----------|---------|-------------|
| `--scene` | (required) | MuJoCo XML scene path |
| `--host` | localhost | Policy server host |
| `--port` | 8000 | Policy server port |
| `--prompt` | (required) | Task prompt |
| `--max_steps` | 300 | Max steps per episode |
| `--stride` | 2 | Apply every stride-th action from action chunk |
| `--episodes` | 1 | Number of consecutive episodes |
| `--randomize` | false | Enable environment randomization |
| `--video` | None | Video output path (.mp4) |

## Quick Start

```bash
# 1. Start policy server (separate terminal)
cd openpi
python scripts/serve_policy.py --port 8000 \
    policy:checkpoint \
    --policy.config pi05_rby1_action_lora_merged \
    --policy.dir "/path/to/checkpoints/19999"

# 2. Run inference
cd mujoco_sim/scripts
python infer_joint.py \
    --scene ../models/mujoco/drawer_test.xml \
    --host localhost --port 8000 \
    --prompt "Open the middle drawer of the cabinet" \
    --max_steps 300 --stride 3 \
    --episodes 5 --randomize \
    --video eval_result.mp4
```

### Example Output

```
=== Episode 1/5 ===
Cabinet Y = +0.090
Step 192: middle_level = -0.11 → SUCCESS (threshold: -0.10)

=== Results ===
Episode 1: SUCCESS (192 steps)
Episode 2: FAIL (300 steps)
Episode 3: SUCCESS (225 steps)
Success rate: 2/5 (40.0%)
```

## Gripper Conversion

- Model output [0,1] (0=open, 1=close) → MuJoCo torque
  - Right: `torque = 50 - 150 * close_value`
  - Left: `torque = -50 + 150 * close_value`
- Gripper state: MuJoCo `ctrl` value → [0,1] (reverse conversion)

## infer_door.py

Door-opening inference client using WebSocket connection to the policy server.

### Key Features
- **WebSocket client**: Uses `websocket_client_policy` for real-time streaming
- **Axis-based grasp check**: Success = door hinge angle > threshold AND grasp detected
- **Domain randomization**: Random door position/orientation per episode
- **FFmpeg video writer**: Direct video encoding during inference

### Usage
```bash
python inference/infer_door.py \
    --scene mujoco_sim/models/mujoco/door_scene.xml \
    --host localhost --port 8000 \
    --prompt "Open the door" \
    --episodes 5 --randomize --video door_eval.mp4
```

## run_eval_door.py / run_eval_door.sh

Automated grid evaluation pipeline for door-opening task.

### Key Features
- **Grid video**: Creates NxN composite video with green (success) / red (fail) borders
- **`--hinge both-split` mode**: Evaluates both left-hinge and right-hinge doors
- **Automated pipeline** (`run_eval_door.sh`): Auto-detects latest checkpoint step → starts server → runs eval → kills server
- **`--grid-only` mode**: Regenerate grid from existing episode videos

### Usage
```bash
# Full automated evaluation
./inference/run_eval_door.sh /path/to/checkpoints

# Grid evaluation only (manual)
python inference/run_eval_door.py \
    --scene mujoco_sim/models/mujoco/door_scene.xml \
    --episodes 8 --hinge both-split \
    --out-dir eval_results/
```

## Dependencies
- MuJoCo 3.5.0
- openpi (Pi05 policy server)
- Python 3.10
