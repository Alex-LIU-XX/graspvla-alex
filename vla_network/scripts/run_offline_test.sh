#!/usr/bin/env bash
# Query a running server and score the reply against the recorded request/response
# pair that ships with the repository.
#
#   1) start a server:            PORT=6666 ./vla_network/scripts/run_server.sh
#   2) in another shell:          PORT=6666 ./vla_network/scripts/run_offline_test.sh
#
# Produces, under vla_network/tools/out/:
#   offline_comparison.png   the picture rendered by vla_network.scripts.offline_test
#   reference_report.json    latency, bbox IoU / error per camera, goal comparison
#   reference_bbox_compare.png
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STORAGE="${VLA_STORAGE_PATH:-$ROOT/storage}"
export VLA_STORAGE_PATH="$STORAGE"
PORT="${PORT:-6666}"
INPUT="${INPUT:-visualization/trial-20250507120350_data.npy}"
OUT="${OUT:-vla_network/tools/out}"

cd "$ROOT"
mkdir -p "$OUT"

echo "==> vla_network.scripts.offline_test (README workflow)"
uv run --no-sync python -m vla_network.scripts.offline_test \
  --port "$PORT" \
  --input "$INPUT" \
  --output "$OUT/offline_comparison.png"

echo
echo "==> numeric comparison against the recording"
uv run --no-sync python -m vla_network.tools.compare_with_reference \
  --port "$PORT" \
  --input "$INPUT" \
  --out "$OUT" \
  --repeat 3
