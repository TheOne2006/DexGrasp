#!/usr/bin/env bash
# Re-evaluate archived generated keypoints on the object-balanced paired test.
set -euo pipefail
if (( $# < 2 || $# > 3 )); then
    echo "Usage: $0 FROZEN_BUNDLE OUTPUT [CPU_WORKERS]" >&2
    exit 2
fi
repo=$(cd "$(dirname "$0")/.." && pwd)
bundle=$(realpath "$1")
mkdir -p "$2"
out=$(realpath "$2")
workers=${3:-16}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
py="$repo/scripts/python.sh"
bench_py=${DEXGRASP_BENCH_PYTHON:-/opt/isaacsim/bin/python}
if [[ ! -e "$out/ik/ready.json" ]]; then
    "$py" "$repo/scripts/decode_generated_grasps.py" "$bundle" "$out/ik" --workers "$workers"
fi
"$bench_py" "$repo/scripts/replay_generated_grasps.py" "$bundle" "$out" --workers "$workers"
"$bench_py" "$repo/scripts/audit_generated_controls.py" "$bundle" "$out"
"$py" "$repo/scripts/summarize_generated_grasps.py" "$out"
"$py" "$repo/scripts/report_generated_grasps.py" "$out"
