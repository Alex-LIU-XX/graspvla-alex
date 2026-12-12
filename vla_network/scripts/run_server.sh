#!/usr/bin/env bash
# Launch the GraspVLA model server (ZMQ ROUTER) and wait until it is ready.
#
#   PORT=6666 ./vla_network/scripts/run_server.sh            # foreground, ctrl-c to stop
#   PORT=6666 ./vla_network/scripts/run_server.sh --compile  # optional torch.compile speed-up
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STORAGE="${VLA_STORAGE_PATH:-$ROOT/storage}"
export VLA_STORAGE_PATH="$STORAGE"
# timm fetches the DINOv2 / SigLIP backbones from the Hugging Face hub at start-up
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

PORT="${PORT:-6666}"
BATCH_SIZE="${BATCH_SIZE:-1}"
CKPT="${CKPT:-$STORAGE/ckpt/exp/graspvla/checkpoint-0/model.safetensors}"

[[ -f "$CKPT" ]] || { echo "checkpoint not found: $CKPT (run vla_network/scripts/prepare_assets.sh)" >&2; exit 1; }

cd "$ROOT"
exec uv run --no-sync python -u -m vla_network.scripts.serve \
  --port "$PORT" \
  --path "$CKPT" \
  --batch-size "$BATCH_SIZE" \
  "$@"
