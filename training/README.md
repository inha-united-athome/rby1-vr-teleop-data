English | [한국어](README_ko.md)

# Training — Pi05 RBY1 LoRA

Configuration and scripts for Pi05 model RBY1 LoRA fine-tuning based on the openpi framework.

### Training Loss (20K steps, merged dataset)
![Training Loss Curve](../assets/images/training_loss_curve.png)

## Structure

```
training/
├── train_rby1.sh                   # Training launch script
└── openpi_config/
    ├── training_config.py          # openpi TrainConfig settings (reference/copy)
    ├── rby1_policy.py              # RBY1 data transform (input/output)
    ├── norm_stats.json             # Normalization stats used for training (final)
    └── norm_stats_joint_limits.json # Joint-limit-based q01/q99 original
scripts/
└── merge_datasets_a0315.py         # Multi-dataset LeRobot merger script
```

## Training Configuration

| Item | Value |
|------|-------|
| Model | Pi05 (PaliGemma + Gemma Action Expert) |
| VLM | gemma_2b — **fully frozen** |
| Action Expert | gemma_300m — **LoRA** (rank=32, alpha=32.0) |
| Batch size | 8 |
| Steps | 20,000 |
| Save interval | 5,000 steps |
| Normalization | Quantile (q01/q99 = physical joint limits) |
| Loss | Flow matching loss |

## Normalization Strategy

Uses **physical joint limits** as q01/q99 instead of data-based quantiles:
- Prevents joint distribution bias across different tasks
- Gripper: keeps [0, 1] range as-is
- Copy `norm_stats_joint_limits.json` → openpi `assets/{config}/rby1/norm_stats.json`

## Dataset Merging

`scripts/merge_datasets_a0315.py`:
- Merges multiple LeRobot v3 datasets into one
- Episode/frame index remapping, tasks.parquet consolidation
- Gripper torque → [0,1] automatic conversion (sim data)
- Video frame count validation + OOB episode skipping

## Usage

### 1. Merge Datasets
```bash
# Edit SOURCE_DATASETS, OUTPUT_DIR in merge_datasets_a0315.py first:
python scripts/merge_datasets_a0315.py
```

### 2. Add openpi Configuration
```bash
# training/openpi_config/rby1_policy.py → openpi/src/openpi/policies/
# training/openpi_config/training_config.py contents → add to openpi config.py
# training/openpi_config/norm_stats.json → openpi/assets/{config_name}/rby1/
```

### 3. Run Training
```bash
# Start new
./training/train_rby1.sh pi05_rby1_action_lora_merged rby1_merged_action_lora

# Resume training
./training/train_rby1.sh pi05_rby1_action_lora_merged rby1_merged_action_lora --resume
```

### 4. Serve Checkpoint
```bash
cd openpi
python scripts/serve_policy.py --port 8000 \
    policy:checkpoint \
    --policy.config pi05_rby1_action_lora_merged \
    --policy.dir "/path/to/checkpoints/19999"
```
