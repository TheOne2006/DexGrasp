#!/usr/bin/env bash
# Re-evaluate archived generated keypoints on the object-balanced paired test.
set -euo pipefail
if (( $# < 2 || $# > 4 )); then
    echo "Usage: $0 FROZEN_BUNDLE OUTPUT [CPU_WORKERS [FORCE_THREADS]]" >&2
    exit 2
fi
repo=$(cd "$(dirname "$0")/../.." && pwd)
bundle=$(realpath "$1")
mkdir -p "$2"
out=$(realpath "$2")
workers=${3:-16}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
py="$repo/scripts/tools/python.sh"
bench_py=${DEXGRASP_BENCH_PYTHON:-$py}
if [[ ! -e "$out/ik/ready.json" ]]; then
    "$py" -m DexGrasp.evaluation.generated.decode "$bundle" "$out/ik" --workers "$workers"
fi
"$bench_py" -m DexGrasp.evaluation.generated.replay "$bundle" "$out" --workers "$workers" --force-threads "${4:-1}"
"$bench_py" -m DexGrasp.evaluation.generated.controls "$bundle" "$out"
"$py" -m DexGrasp.evaluation.generated.summary "$out"
"$py" -m DexGrasp.evaluation.generated.report "$out"
