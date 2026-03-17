#!/usr/bin/env bash
set -euo pipefail

# === RBY1 Door Action LoRA Training Script ===
PYTHON="/home/user/molmo_ws/venv/bin/python"
OPENPI_DIR="/home/user/vr_ws/openpi"
LOG_FILE="/home/user/vr_ws/train_door_v2.log"
CONFIG="pi05_rby1_door_action_lora"

# Kill any existing inference server hogging GPU
pkill -f "serve_policy.*door" 2>/dev/null && echo "Killed existing inference server" && sleep 2 || true

echo "Starting training: ${CONFIG}"
echo "Log: ${LOG_FILE}"
echo "Python: ${PYTHON}"

cd "${OPENPI_DIR}"
PYTHONPATH=src nohup "${PYTHON}" scripts/train.py "${CONFIG}" > "${LOG_FILE}" 2>&1 &
TRAIN_PID=$!
echo "PID: ${TRAIN_PID}"

# Wait a bit and check it's still running
sleep 10
if kill -0 "${TRAIN_PID}" 2>/dev/null; then
    echo "Training started successfully. Monitor with:"
    echo "  tail -f ${LOG_FILE}"
else
    echo "ERROR: Training exited early. Check log:"
    tail -20 "${LOG_FILE}"
    exit 1
fi
