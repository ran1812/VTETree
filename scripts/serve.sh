#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
if [[ $# != 2 ]]; then
    echo "Usage: bash scripts/serve.sh {detector|depth|sam2} MODEL_DIRECTORY" >&2
    exit 2
fi
case "$1" in
    detector) asset=weights/groundingdino_swint_ogc.pth ;;
    depth) asset=torchhub/facebookresearch_dinov2_main/hubconf.py ;;
    sam2) asset=checkpoints/sam2.1_hiera_base_plus.pt ;;
    *) echo "Unknown expert: $1" >&2; exit 2 ;;
esac
cd "$2"
if [[ ! -f "$asset" ]]; then
    echo "Missing $PWD/$asset. See vision_experts/README.md." >&2
    exit 1
fi
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export GRADIO_ANALYTICS_ENABLED=False
export NO_PROXY="localhost,127.0.0.1${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"
exec python -u "$root/vision_experts/${1}_server.py"
