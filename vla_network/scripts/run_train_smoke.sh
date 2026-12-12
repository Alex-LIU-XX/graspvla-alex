#!/usr/bin/env bash
# Single-GPU training smoke test of the released framework.
#
#   ./vla_network/scripts/prepare_mini_dataset.sh       # 2 shards of SynGrasp-1B
#   ./vla_network/scripts/run_train_smoke.sh            # from scratch, 10 steps
#   CKPT=1 ./vla_network/scripts/run_train_smoke.sh     # continue from the release
#
# The flags mirror the README example (which targets 8 GPUs) with the batch size,
# step count and scale that fit one 24-46 GB GPU: device_bs=2, global_bs=2,
# num_workers=0, 10 optimizer steps, FSDP disabled.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STORAGE="${VLA_STORAGE_PATH:-$ROOT/storage}"
export VLA_STORAGE_PATH="$STORAGE"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
# exp_name != "debug" makes the trainer report to wandb; run it offline unless a
# WANDB_API_KEY is configured.
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_SILENT=true

DATA="${DATA:-$STORAGE/data/SynGrasp-1B-mini}"
STEPS="${STEPS:-10}"
SAVE_STEPS="${SAVE_STEPS:-$STEPS}"   # SAVE_STEPS=10000 skips the ~15 GB checkpoint
EXP_NAME="${EXP_NAME:-debug}"
CKPT_ARG=()
if [[ "${CKPT:-0}" == "1" ]]; then
  CKPT_ARG=(--ckpt "$STORAGE/ckpt/exp/graspvla/checkpoint-0/model.safetensors" --reuse_preprocessor 1)
  EXP_NAME="${EXP_NAME:-debug_ft}"
fi

[[ -d "$DATA" ]] || { echo "mini dataset missing: $DATA (run vla_network/scripts/prepare_mini_dataset.sh)" >&2; exit 1; }

cd "$ROOT"
uv run --no-sync torchrun --nnodes 1 --nproc-per-node 1 --master-port 9265 \
  --module vla_network.scripts.train_vla \
  --exp_name "$EXP_NAME" \
  "${CKPT_ARG[@]}" \
  --train_datasets "$DATA,lerobot_franka_dataset,1" \
  --val_datasets "$DATA,lerobot_franka_dataset,1" \
  --global_bs 2 \
  --device_bs 2 \
  --num_workers 0 \
  --shuffle_buffer_size 8 \
  --count_num 32 \
  --save_step "$SAVE_STEPS" \
  --max_steps "$STEPS" \
  --eval_step 10000 \
  --deepspeed none \
  --fsdp "" \
  --grad_ckpt 1 \
  --pred cot_flow_matching \
  --action_expert 1 \
  --backbone_2d dinosiglip \
  --image_keys left,right \
  --dt 0.3 \
  --proprio_steps 2 \
  --action_steps 4 \
  --max_proprio_dim 7 \
  --max_action_dim 7 \
  --max_goal_dim 6 \
  "$@"
