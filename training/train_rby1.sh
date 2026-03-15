#!/bin/bash
# RBY1 Pi05 LoRA Training Script
# Usage: ./train_rby1.sh [config_name] [exp_name] [--resume]
#
# Examples:
#   ./train_rby1.sh pi05_rby1_action_lora_merged rby1_merged_action_lora
#   ./train_rby1.sh pi05_rby1_action_lora_merged rby1_merged_action_lora --resume

set -e

CONFIG="${1:-pi05_rby1_action_lora_merged}"
EXP_NAME="${2:-rby1_merged_action_lora}"
RESUME_FLAG="${3:-}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-/media/user/T7/openpi_checkpoints}"
OPENPI_DIR="${OPENPI_DIR:-$(dirname "$(realpath "$0")")/../../openpi}"
LOG_FILE="train_${EXP_NAME}.log"

cd "$OPENPI_DIR"
export PYTHONPATH=src:$PYTHONPATH
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9

echo "=== RBY1 Pi05 LoRA Training ==="
echo "  Config:      $CONFIG"
echo "  Exp name:    $EXP_NAME"
echo "  Checkpoint:  $CHECKPOINT_DIR"
echo "  Log file:    $LOG_FILE"
echo ""

ARGS="--exp-name=$EXP_NAME --checkpoint-base-dir=$CHECKPOINT_DIR"

if [ "$RESUME_FLAG" = "--resume" ]; then
    ARGS="$ARGS --resume"
    echo "  Mode: RESUME from last checkpoint"
else
    ARGS="$ARGS --overwrite"
    echo "  Mode: FRESH start (overwrite)"
fi

echo ""
echo "To monitor: tail -f $LOG_FILE"
echo ""

python3 scripts/train.py "$CONFIG" $ARGS 2>&1 | tee "$LOG_FILE"
