#!/usr/bin/env bash
# Create the locked Python environment described by uv.lock (python 3.12, torch
# 2.7.1+cu126, transformers 4.57.0, lerobot 0.4.2) and install flash-attn.
#
# Notes on this host (see docs/reproduction/README.md for the full story):
#   * the default PyPI mirror configured in pyproject.toml rejects concurrent
#     downloads with 403, so we pass a different index explicitly;
#   * the pinned flash-attn wheel is hosted on github.com, whose release assets are
#     intermittently unreachable, so we fetch it through a mirror and install it
#     separately (`--no-deps`, it only matters for attn_implementation=flash_attention_2).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STORAGE="${VLA_STORAGE_PATH:-$ROOT/storage}"
INDEX="${UV_INDEX:-https://mirrors.aliyun.com/pypi/simple/}"
WHEEL_NAME="flash_attn-2.8.0.post2+cu12torch2.7cxx11abiFALSE-cp312-cp312-linux_x86_64.whl"
WHEEL_URL="https://ghfast.top/https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.0.post2/$WHEEL_NAME"

cd "$ROOT"
mkdir -p "$STORAGE/vendor"

# 1. flash-attn wheel (optional at runtime, but part of the locked environment)
if [[ ! -f "$STORAGE/vendor/$WHEEL_NAME" ]]; then
  echo "==> downloading $WHEEL_NAME"
  for attempt in 1 2 3 4 5; do
    if curl -sSL --retry 5 --retry-all-errors -C - \
        -o "$STORAGE/vendor/$WHEEL_NAME" "$WHEEL_URL"; then
      break
    fi
    echo "    retry $attempt"
    sleep 3
  done
fi
[[ -f "$STORAGE/vendor/$WHEEL_NAME" ]] || { echo "flash-attn wheel download failed" >&2; exit 1; }

# 2. sync the locked environment without the direct-URL dependency, then install the
#    wheel by path.  uv insists on fetching the http(s) URL from pyproject.toml even
#    with --no-install-package, so the dependency is temporarily commented out.
echo "==> uv sync (locked)"
cp pyproject.toml "$STORAGE/pyproject.toml.repro.bak"
cp uv.lock "$STORAGE/uv.lock.repro.bak"
restore() { cp "$STORAGE/pyproject.toml.repro.bak" pyproject.toml; cp "$STORAGE/uv.lock.repro.bak" uv.lock; }
trap restore EXIT

sed -i '/^    "flash-attn",$/d' pyproject.toml
sed -i '/^\[tool.uv.sources\]$/,$d' pyproject.toml
uv sync --default-index "$INDEX"
restore
trap - EXIT

echo "==> installing flash-attn"
uv pip install --no-deps "$STORAGE/vendor/$WHEEL_NAME"

echo "==> verifying"
VLA_STORAGE_PATH="$STORAGE" uv run --no-sync python - <<'PY'
import torch, transformers, lerobot, flash_attn
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("transformers", transformers.__version__)
print("lerobot", lerobot.__version__)
print("flash_attn", flash_attn.__version__)
PY
echo "environment ready"
