#!/usr/bin/env bash
# Download two shards of SynGrasp-1B (~1.5 GB) so the training pipeline can be run
# end-to-end on a single GPU.  The full dataset is 4.9 TB / 1256 shards.
#
# Layout produced (matches what LeRobotFrankaDataset._discover_dataset_roots expects):
#   $VLA_STORAGE_PATH/data/SynGrasp-1B-mini/<shard-uuid>/{data,meta,videos}/...
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STORAGE="${VLA_STORAGE_PATH:-$ROOT/storage}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
DEST="$STORAGE/data/SynGrasp-1B-mini"
BASE="$HF_ENDPOINT/datasets/vegebirrd/SynGrasp-1B/resolve/main/front-side-290cat-500w_lerobot"
SHARDS=("021d4389-af08-4842-919f-39d531ba559a" "013c0f7a-60d5-4a91-a696-060c72df856b")

mkdir -p "$DEST"

for shard in "${SHARDS[@]}"; do
  echo "==> shard $shard"
  # files that LeRobotFrankaDataset reads: frame parquet, episode metadata, both videos
  for rel in \
    "data/chunk-000/file-000.parquet" \
    "meta/episodes/chunk-000/file-000.parquet" \
    "meta/info.json" \
    "meta/stats.json" \
    "meta/tasks.parquet" \
    "videos/observation.rgbs.front/chunk-000/file-000.mp4" \
    "videos/observation.rgbs.side/chunk-000/file-000.mp4"; do
    out="$DEST/$shard/$rel"
    mkdir -p "$(dirname "$out")"
    if [[ -s "$out" ]]; then
      echo "    skip $rel"
      continue
    fi
    echo "    get  $rel"
    mkdir -p "$(dirname "$out")"
    curl -sSL --retry 5 --retry-all-errors -C - -o "$out" "$BASE/$shard/$rel"
  done
done

echo
du -sh "$DEST"
