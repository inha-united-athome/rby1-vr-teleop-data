English | [한국어](README_ko.md)

# RBY1 Training — Pi05 LoRA Fine-tuning

Configuration and scripts for Pi05 model RBY1 LoRA fine-tuning based on the openpi framework.

### Training Loss (20K steps, merged dataset)
![Training Loss Curve](assets/images/training_loss_curve.png)

> 📌 See [`main`](../../tree/main) branch for data collection, [`feature/inference`](../../tree/feature/inference) branch for inference testing.

## Branches

| Branch | Description |
|--------|-------------|
| [`main`](../../tree/main) | Data collection — VR teleop, sim recording, real robot recording |
| **`feature/training`** | **Training — openpi Pi05 LoRA training config, dataset merging, normalization stats** |
| [`feature/inference`](../../tree/feature/inference) | Inference — Trained model inference in MuJoCo sim environment (joint-space) |
| [`feature/dataset`](../../tree/feature/dataset) | Datasets — LeRobot v3 format raw + mirror-augmented data (git-lfs) |

## Structure

```
training/
├── train_rby1.sh                   # General training launch script
├── train_door.sh                   # Door-specific training launch script
└── openpi_config/
    ├── training_config.py          # openpi TrainConfig settings (6 configs, reference/copy)
    ├── rby1_policy.py              # RBY1 data transform (input/output)
    ├── norm_stats.json             # Normalization stats used for training (final)
    └── norm_stats_joint_limits.json # Joint-limit-based q01/q99 original
scripts/
├── augment_rby1_mirror.py          # L/R mirror augmentation (unified)
├── merge_datasets_a0315.py         # Multi-task dataset merger
├── merge_door_datasets.py          # Door-only dataset merger
└── merge_drawer_only.py            # Drawer-only dataset merger
```

## Training Configurations

| Config Name | LoRA Target | Dataset | Steps |
|-------------|-------------|---------|-------|
| `pi05_rby1_lora` | VLM + Action | single | 10K |
| `pi05_rby1_action_lora` | Action only | single | 5K |
| `pi05_rby1_action_lora_merged` | Action only | a0315_augmented | 20K |
| `pi05_rby1_door_action_lora` | Action only | door_augmented | 10K |
| `pi05_rby1_drawer_lora` | Action only | a0315_drawer_augmented | 40K |
| `pi05_rby1_vlm_lora_merged` | VLM + Action | a0315_augmented | 20K |

Common settings: Pi05 (PaliGemma + Gemma Action Expert), LoRA rank=32, flow matching loss, quantile normalization (q01/q99 = physical joint limits).

## Normalization Strategy

Uses **physical joint limits** as q01/q99 instead of data-based quantiles:
- Prevents joint distribution bias across different tasks
- Gripper: keeps [0, 1] range as-is
- Copy `norm_stats_joint_limits.json` → openpi `assets/{config}/rby1/norm_stats.json`

## Dataset Merging & Augmentation

| Script | Output | Description |
|--------|--------|-------------|
| `scripts/merge_datasets_a0315.py` | a0315_merged | Merge 4-task multi-source datasets |
| `scripts/merge_door_datasets.py` | door_merged | Merge door-only datasets |
| `scripts/merge_drawer_only.py` | a0315_drawer_only | Extract drawer tasks from a0315 |
| `scripts/augment_rby1_mirror.py` | *_augmented | L/R mirror augmentation (any dataset) |

All merge scripts: episode/frame index remapping, tasks.parquet consolidation, gripper torque → [0,1] conversion, video frame count validation.

## Quick Start

### 1. Merge & Augment
```bash
# Merge datasets
python scripts/merge_datasets_a0315.py
python scripts/merge_door_datasets.py
python scripts/merge_drawer_only.py

# Mirror augmentation
python scripts/augment_rby1_mirror.py --src door_merged --out door_augmented
```

### 2. Add openpi Configuration
```bash
# training/openpi_config/rby1_policy.py → openpi/src/openpi/policies/
# training/openpi_config/training_config.py contents → add to openpi config.py
# training/openpi_config/norm_stats.json → openpi/assets/{config_name}/rby1/
```

### 3. Run Training
```bash
# Multi-task (general)
./training/train_rby1.sh pi05_rby1_action_lora_merged rby1_merged_action_lora

# Door-specific
./training/train_door.sh

# Resume
./training/train_rby1.sh pi05_rby1_action_lora_merged rby1_merged_action_lora --resume
```

### 4. Serve Checkpoint
```bash
cd openpi
python scripts/serve_policy.py --port 8000 \
    policy:checkpoint \
    --policy.config pi05_rby1_door_action_lora \
    --policy.dir "/path/to/checkpoints/9999"
```

## Dependencies
- openpi (Pi05 + JAX/Flax)
- LeRobot v3.0
- Python 3.10
