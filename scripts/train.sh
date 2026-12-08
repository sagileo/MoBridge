#!/usr/bin/env bash
# Multi-node DeepSpeed ZeRO-1 training launcher.
# Run on every participating node with its own NODE_RANK and the same MASTER_ADDR.
set -euo pipefail
cd "$(dirname "$0")/.."
nnodes=${NNODES:-1}
rank=${NODE_RANK:-0}
nproc=${GPUS_PER_NODE:-8}
port=${MASTER_PORT:-29600}
[[ "$nnodes" =~ ^[1-9][0-9]*$ && "$nproc" =~ ^[1-9][0-9]*$ && "$rank" =~ ^[0-9]+$ && $rank -lt $nnodes ]] || {
  echo "Invalid NNODES, GPUS_PER_NODE, or NODE_RANK" >&2
  exit 2
}
if (( nnodes > 1 )); then
  : "${MASTER_ADDR:?Set MASTER_ADDR to the network-reachable address of node 0}"
fi
export MOBRIDGE_EXPECTED_WORLD_SIZE=$((nnodes * nproc))
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-2}
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
exec "${PYTHON:-python}" -m accelerate.commands.launch \
  --config_file configs/accelerate.yaml \
  --deepspeed_multinode_launcher standard \
  --num_machines "$nnodes" \
  --machine_rank "$rank" \
  --main_process_ip "${MASTER_ADDR:-127.0.0.1}" \
  --main_process_port "$port" \
  --num_processes "$MOBRIDGE_EXPECTED_WORLD_SIZE" \
  scripts/train.py "$@"
