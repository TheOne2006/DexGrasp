#!/usr/bin/env bash
# Immediate stage for a completed partition, resuming only atomic missing blocks.
set -euo pipefail
name=$1; start=$2; end=$3
if (( start>=36000 )); then export INCLUDE_TEST=1; fi
p=scripts/tools/python.sh
if [[ ! -f "$WORK/extra/$name/jobs.json" ]]; then
    nice -n 10 "$p" -B -u "$SRC/hard_cases.py" "$name" "$start" "$end"
fi
if [[ "$(wc -c < "$WORK/extra/$name/jobs.json")" -lt 4 ]]; then echo 'No unresolved scenes'; exit 0; fi
mapfile -t selected < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits |awk -F, '$2+0<128 {print $1}')
if (( ${#selected[@]}==0 )); then echo 'No idle Train GPU'; exit 20; fi
run=extra-${name}-${4:-a}
"$p" -B -u "$SRC/floating.py" "$run" --extra "$name" --gpus "${selected[@]}"
nice -n 13 "$p" -B -u "$SRC/recover.py" "$name" 12

