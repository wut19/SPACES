#!/usr/bin/env bash
# Launch the web-served, mouse-driven 3D warm-start picker.
#
# Uses the active environment's python (set SAM3_PYTHON to use another one).
# Serves over HTTP so you can drive the camera with the mouse from a remote browser.
#
# Usage:
#   src/spaces/extrinsic/run_warmstart_web.sh <episode_json> [camera] [output_dir] [port]
# Example:
#   src/spaces/extrinsic/run_warmstart_web.sh \
#     "data/droid_cei/Sun_Jun_11_14_38_15_2023/Sun_Jun_11_14:38:15_2023/Sun_Jun_11_14:38:15_2023.json" \
#     ext1 /tmp/ext1_warmstart 8000
#
# Then browse http://<server-ip>:<port>/  (or tunnel: ssh -L 8000:localhost:8000 ...)

set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PY="${SAM3_PYTHON:-python}"

EPISODE_JSON="${1:?usage: run_warmstart_web.sh <episode_json> [camera] [output_dir] [port]}"
CAMERA="${2:-ext1}"
OUTPUT="${3:-}"   # default: <dataset_root>/<camera>_ext_param (per dataset; handled by the tool)
PORT="${4:-8000}"

OUTPUT_ARG=()
if [ -n "$OUTPUT" ]; then OUTPUT_ARG=(--output "$OUTPUT"); fi

cd "$REPO_DIR"
echo "[run_warmstart_web] camera=$CAMERA output=${OUTPUT:-<dataset_root>/${CAMERA}_ext_param} port=$PORT  python=$PY"
exec "$PY" -u -m spaces.extrinsic.gui_web \
  --episode_json "$EPISODE_JSON" \
  --camera "$CAMERA" \
  --mask_root data/droid_masks \
  --fallback_fx 300 --fallback_fy 300 --fallback_cx 640 --fallback_cy 360 \
  "${OUTPUT_ARG[@]}" \
  --host 0.0.0.0 --port "$PORT"
