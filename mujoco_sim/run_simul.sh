#!/usr/bin/env bash
set -e

# default
TELEOP=false
ENVS="base"
LOCAL_IP=""
QUEST_IP=""
RECORD=false
RECORD_TASK=""
RECORD_EPISODES=""
RECORD_FPS=""
RECORD_OUTPUT=""

# parse options
while [[ $# -gt 0 ]]; do
  case "$1" in
    --teleop)
      TELEOP="$2"
      shift 2
      ;;
    --envs)
      ENVS="$2"
      shift 2
      ;;
    --local_ip)
      LOCAL_IP="$2"
      shift 2
      ;;
    --quest_ip)
      QUEST_IP="$2"
      shift 2
      ;;
    --record)
      RECORD=true
      shift
      ;;
    --task)
      RECORD_TASK="$2"
      shift 2
      ;;
    --episodes)
      RECORD_EPISODES="$2"
      shift 2
      ;;
    --fps)
      RECORD_FPS="$2"
      shift 2
      ;;
    --output)
      RECORD_OUTPUT="$2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1"
      exit 1
      ;;
  esac
done

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scripts"
INTEGRATION_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../integration"

# colors
GREEN="\033[0;32m"
BLUE="\033[0;34m"
YELLOW="\033[0;33m"
RED="\033[0;31m"
BOLD="\033[1m"
NC="\033[0m"

log_run() {
  echo -e "${GREEN}${BOLD}▶ RUN${NC}   ${BLUE}$1${NC}"
}

log_err() {
  echo -e "${RED}${BOLD}✖ ERROR${NC} $1"
}

log_header() {
  echo -e "${YELLOW}${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
  echo -e "${YELLOW}${BOLD}▶ MODE : TELEOP=${TELEOP} / ENVS=${ENVS:-none}${NC}"
  echo -e "${YELLOW}${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
}

log_header

case "$ENVS" in
  base|home) ;;
  *)
    log_err "--envs must be 'base' or 'home'"
    exit 1
    ;;
esac

CONFIG_NAME="cfg_rby1_${ENVS}"

# Build Hydra overrides for --record
HYDRA_OVERRIDES=()
if [[ "$RECORD" == "true" ]]; then
  HYDRA_OVERRIDES+=(record.enabled=true)
  [[ -n "$RECORD_TASK" ]]     && HYDRA_OVERRIDES+=("record.task=$RECORD_TASK")
  [[ -n "$RECORD_EPISODES" ]] && HYDRA_OVERRIDES+=("record.episodes=$RECORD_EPISODES")
  [[ -n "$RECORD_FPS" ]]      && HYDRA_OVERRIDES+=("record.fps=$RECORD_FPS")
  [[ -n "$RECORD_OUTPUT" ]]   && HYDRA_OVERRIDES+=("record.output=$RECORD_OUTPUT")
fi

if [[ "$TELEOP" == "false" ]]; then
  log_run "sim_launch.py (${ENVS})"
  ( cd "$SCRIPTS_DIR" && python3 "sim_launch.py" --config-name "$CONFIG_NAME" "${HYDRA_OVERRIDES[@]}" )

elif [[ "$TELEOP" == "vr" ]]; then
  log_run "sim_launch.py (${ENVS}) + sim_vr_teleop.py"

  # Start sim in background
  ( cd "$SCRIPTS_DIR" && python3 "sim_launch.py" --config-name "$CONFIG_NAME" "${HYDRA_OVERRIDES[@]}" ) &
  SIM_PID=$!

  sleep 2  # wait for sim to initialize

  # Build VR teleop args
  VR_ARGS=()
  [[ -n "$LOCAL_IP" ]] && VR_ARGS+=(--local_ip "$LOCAL_IP")
  [[ -n "$QUEST_IP" ]] && VR_ARGS+=(--meta_quest_ip "$QUEST_IP")

  log_run "sim_vr_teleop.py ${VR_ARGS[*]}"
  python3 "$INTEGRATION_DIR/sim_vr_teleop.py" "${VR_ARGS[@]}"

  # When VR teleop exits, kill sim
  kill "$SIM_PID" 2>/dev/null || true
  wait "$SIM_PID" 2>/dev/null || true

else
  log_err "--teleop must be 'false' or 'vr'"
  exit 1
fi