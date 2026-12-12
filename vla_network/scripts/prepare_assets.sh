#!/usr/bin/env bash
# Download the GraspVLA checkpoint, its experiment metadata, and the InternLM2-1.8B
# backbone into $VLA_STORAGE_PATH, laying the files out the way the loader expects:
#
#   $VLA_STORAGE_PATH/ckpt/exp/graspvla/
#   ├── config.json
#   ├── preprocessor.npz
#   └── checkpoint-0/model.safetensors
#   $VLA_STORAGE_PATH/ckpt/pretrained/internlm/internlm2-1_8b/
#
# Every download is resumable, so re-running the script after an interruption
# continues where it stopped.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STORAGE="${VLA_STORAGE_PATH:-$ROOT/storage}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

EXP_DIR="$STORAGE/ckpt/exp/graspvla"
CKPT_DIR="$EXP_DIR/checkpoint-0"
LLM_DIR="$STORAGE/ckpt/pretrained/internlm/internlm2-1_8b"

mkdir -p "$CKPT_DIR" "$LLM_DIR"

# fetch <url> <dest> [expected_bytes]
fetch() {
  local url="$1" dest="$2" expected="${3:-}"
  if [[ -n "$expected" && -f "$dest" ]]; then
    local have
    have="$(stat -c %s "$dest")"
    if [[ "$have" == "$expected" ]]; then
      echo "  [skip] $(basename "$dest") already complete ($have bytes)"
      return 0
    fi
  fi
  echo "  [get ] $url"
  for attempt in 1 2 3 4 5; do
    if curl -sSL --retry 5 --retry-all-errors --connect-timeout 30 -C - -o "$dest" "$url"; then
      if [[ -z "$expected" || "$(stat -c %s "$dest")" == "$expected" ]]; then
        echo "  [ok  ] $(basename "$dest")"
        return 0
      fi
    fi
    echo "  [retry $attempt] $(basename "$dest")"
    sleep 3
  done
  echo "  [fail] could not download $url" >&2
  return 1
}

echo "==> GraspVLA experiment metadata"
fetch "$HF_ENDPOINT/vegebirrd/GraspVLA/resolve/main/config.json" "$EXP_DIR/config.json"
fetch "$HF_ENDPOINT/vegebirrd/GraspVLA/resolve/main/preprocessor.npz" "$EXP_DIR/preprocessor.npz"

echo "==> GraspVLA checkpoint (12.6 GB, the slow one)"
fetch "$HF_ENDPOINT/vegebirrd/GraspVLA/resolve/main/checkpoint/model.safetensors" \
      "$CKPT_DIR/model.safetensors" 12624643076

echo "==> InternLM2-1.8B backbone (serving loads it before overwriting with the checkpoint)"
for f in config.json configuration_internlm2.py generation_config.json modeling_internlm2.py \
         special_tokens_map.json tokenization_internlm2.py tokenization_internlm2_fast.py \
         tokenizer.json tokenizer.model tokenizer_config.json pytorch_model.bin; do
  fetch "$HF_ENDPOINT/internlm/internlm2-1_8b/resolve/main/$f" "$LLM_DIR/$f"
done

echo
echo "Assets ready under $STORAGE"
find "$STORAGE/ckpt" -maxdepth 4 -type f -printf '%10s  %p\n' | sort -k2
