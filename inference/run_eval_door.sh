#!/usr/bin/env bash
#
# Door evaluation: start policy server → run grid eval → kill server
#
# Usage:
#   # Evaluate latest (step 20000):
#   bash run_eval_door.sh
#
#   # Evaluate specific checkpoint step:
#   bash run_eval_door.sh 10000
#
#   # Only regenerate grid videos (no inference):
#   bash run_eval_door.sh --grid-only

set -euo pipefail

ROOT_DIR="/home/user/vr_ws"
OPENPI_DIR="$ROOT_DIR/openpi"
VENV_PYTHON="/home/user/molmo_ws/venv/bin/python"
EVAL_SCRIPT="$ROOT_DIR/run_eval_door.py"

CONFIG_NAME="pi05_rby1_door_action_lora"
CHECKPOINT_BASE="/media/user/T7/openpi_checkpoints/pi05_rby1_door_action_lora/rby1_door_action_lora"

PORT=8000
SEED=42
EPISODES=9

# ── Parse arguments ──────────────────────────────────────────────────
STEP=""
GRID_ONLY=false

for arg in "$@"; do
  case "$arg" in
    --grid-only) GRID_ONLY=true ;;
    [0-9]*)      STEP="$arg" ;;
  esac
done

# Auto-detect latest checkpoint step
if [[ -z "$STEP" ]]; then
  STEP=$(ls -1 "$CHECKPOINT_BASE" 2>/dev/null | sort -n | tail -1)
  if [[ -z "$STEP" ]]; then
    echo "ERROR: No checkpoint found in $CHECKPOINT_BASE" >&2
    exit 1
  fi
  echo "Auto-detected latest checkpoint: step $STEP"
fi

CHECKPOINT_DIR="$CHECKPOINT_BASE/$STEP"
OUTPUT_DIR="$ROOT_DIR/eval_door/step_${STEP}"
LABEL="Door LoRA (step ${STEP})"

if [[ ! -d "$CHECKPOINT_DIR" ]]; then
  echo "ERROR: Checkpoint not found: $CHECKPOINT_DIR" >&2
  exit 1
fi

echo "======================================================================"
echo "  Door Evaluation"
echo "  Config:     $CONFIG_NAME"
echo "  Checkpoint: $CHECKPOINT_DIR"
echo "  Output:     $OUTPUT_DIR"
echo "  Episodes:   $EPISODES"
echo "  Port:       $PORT"
echo "======================================================================"

# ── Grid-only mode ───────────────────────────────────────────────────
if $GRID_ONLY; then
  echo "Grid-only mode — skipping server start"
  MUJOCO_GL=egl "$VENV_PYTHON" "$EVAL_SCRIPT" \
    --seed "$SEED" \
    --output-dir "$OUTPUT_DIR" \
    --episodes "$EPISODES" \
    --port "$PORT" \
    --label "$LABEL" \
    --grid-only
  exit 0
fi

# ── Kill any existing server on same port ────────────────────────────
pkill -f "serve_policy.py --port ${PORT}" 2>/dev/null || true
sleep 2

# ── Start policy server ─────────────────────────────────────────────
SERVER_LOG="$ROOT_DIR/server_door_eval.log"
rm -f "$SERVER_LOG"

(
  cd "$OPENPI_DIR"
  PYTHONPATH=src nohup "$VENV_PYTHON" scripts/serve_policy.py --port "$PORT" \
    policy:checkpoint --policy.config "$CONFIG_NAME" --policy.dir "$CHECKPOINT_DIR" \
    > "$SERVER_LOG" 2>&1
) &
SERVER_PID=$!
echo "Server PID: $SERVER_PID (log: $SERVER_LOG)"

# ── Wait for server ready ────────────────────────────────────────────
echo -n "Waiting for server..."
for i in $(seq 1 180); do
  if grep -q "server listening on 0.0.0.0:${PORT}" "$SERVER_LOG" 2>/dev/null; then
    echo " ready! (${i}s)"
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo " FAILED (server exited)"
    tail -30 "$SERVER_LOG" >&2 || true
    exit 1
  fi
  echo -n "."
  sleep 2
done

if ! grep -q "server listening on 0.0.0.0:${PORT}" "$SERVER_LOG" 2>/dev/null; then
  echo " TIMEOUT"
  kill "$SERVER_PID" 2>/dev/null || true
  tail -30 "$SERVER_LOG" >&2 || true
  exit 1
fi

# ── Run evaluation ───────────────────────────────────────────────────
EVAL_LOG="$ROOT_DIR/eval_door_step${STEP}.log"
(
  cd "$ROOT_DIR"
  MUJOCO_GL=egl "$VENV_PYTHON" "$EVAL_SCRIPT" \
    --seed "$SEED" \
    --output-dir "$OUTPUT_DIR" \
    --episodes "$EPISODES" \
    --port "$PORT" \
    --label "$LABEL"
) 2>&1 | tee "$EVAL_LOG"

# ── Cleanup ──────────────────────────────────────────────────────────
echo "Stopping server (PID $SERVER_PID)..."
kill "$SERVER_PID" 2>/dev/null || true
wait "$SERVER_PID" 2>/dev/null || true

echo
echo "======================================================================"
echo "  Door evaluation complete"
echo "  Results: $OUTPUT_DIR"
echo "  Log:     $EVAL_LOG"
echo "======================================================================"
