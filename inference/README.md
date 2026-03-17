English | [한국어](README_ko.md)

# Inference — MuJoCo Simulation

Inference testing of trained Pi05 LoRA models in MuJoCo simulation environment.

### Drawer Pull — Success Episode (stride=3, 20K checkpoint)
![Inference Success](../assets/images/inference_drawer_success.png)

## Structure

```
mujoco_sim/
├── scripts/
│   ├── sim_launch.py           # MuJoCo sim + ROS2 (existing)
│   └── infer_joint.py          # [NEW] Joint-space inference client
└── models/mujoco/
    ├── drawer_test.xml         # [NEW] Drawer pull task scene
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
| `--prompt` | (required) | Task prompt (e.g., "Open the middle drawer") |
| `--max_steps` | 300 | Max steps per episode |
| `--stride` | 2 | Apply every stride-th action from action chunk |
| `--episodes` | 1 | Number of consecutive episodes |
| `--randomize` | false | Enable environment randomization |
| `--video` | None | Video output path (.mp4) |

### Usage Example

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
    --max_steps 300 \
    --stride 3 \
    --episodes 5 \
    --randomize \
    --video eval_result.mp4
```

### Example Output

```
=== Episode 1/5 ===
Cabinet Y = +0.090
Step 50: middle_level = -0.02
Step 100: middle_level = -0.08
Step 192: middle_level = -0.11 → SUCCESS (threshold: -0.10)

=== Results ===
Episode 1: SUCCESS (192 steps)
Episode 2: FAIL (300 steps)
Episode 3: SUCCESS (225 steps)
...
Success rate: 2/5 (40.0%)
```

## drawer_test.xml

MuJoCo scene for the drawer pull task:
- `cabinet_root` body (pos="0.65 0.30 0.75")
- `middle_level`: slide joint (range=[-0.16, 0.01], Y-axis)
- `middle_handle` site (pos="0 -0.10 0.110") ← handle for the robot to grasp

## Notes

- Gripper action conversion: model output [0,1] (0=open, 1=close) → MuJoCo torque
  - Right: `torque = 50 - 150 * close_value`
  - Left: `torque = -50 + 150 * close_value`
- Gripper state: MuJoCo `ctrl` value → [0,1] (reverse conversion)
