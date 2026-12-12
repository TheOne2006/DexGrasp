#!/usr/bin/env bash
# One process per requested GPU. The FM runner owns all model, sampler, resume,
# SyncBN, scheduler, optimizer, and checkpoint semantics.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
if [[ $# -eq 1 && ( $1 == --help || $1 == -h ) ]]; then
    exec "$repo/scripts/tools/python.sh" -c 'from DexGrasp.train.distributed import main; main()' "$1"
fi
if [[ -z ${CUDA_VISIBLE_DEVICES:-} ]]; then
    echo 'Set CUDA_VISIBLE_DEVICES to the physical GPUs reserved for training.' >&2
    exit 2
fi
IFS=, read -r -a devices <<< "$CUDA_VISIBLE_DEVICES"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
exec "$repo/scripts/tools/python.sh" -m torch.distributed.run --standalone \
    --nproc-per-node="${#devices[@]}" "$repo/scripts/2026-11-10/train_fm_ddp.py" "$@"
