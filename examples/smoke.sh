#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
device="${1:-cpu}"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
python tests/tiny.py "$work/model"
python repair.py --model "$work/model" --device "$device" \
    --quant nf4 --rank full --calibration-data examples/calibration.jsonl \
    --num-samples 4 --max-new-tokens 4 --output-dir "$work/adapter"
python inference.py --model "$work/model" --device "$device" \
    --adapter "$work/adapter" --prompt "Why is the sky blue?" --max-new-tokens 4
echo "ReQOR smoke test passed on $device"
