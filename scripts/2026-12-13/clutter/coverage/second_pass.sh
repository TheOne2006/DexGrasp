#!/usr/bin/env bash
# Only the pre-selected focus may request a new conditional pass. Training context already had a full first pass.
set -euo pipefail
p=scripts/tools/python.sh
export CLUTTER_TEAM="$(dirname "$DATA")"
export COVERAGE=1 STAGE="$VOL" RELEASE="$V2"
while (( $# )); do
  name=$1;start=$2;end=$3;shift 3
  jobs="$WORK/extra/$name/jobs.json"
  if [[ ! -f "$jobs" ]]; then
    nice -n 11 "$p" -B -u "$SRC/hard_cases.py" "$name" "$start" "$end"
  fi
  if (( $(wc -c < "$jobs") <4 ));then echo "Solved $name";continue; fi
  if [[ ! -f "$OUT/receipts/$name-recovery.json" ]]; then
    mapfile -t gpu < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits|awk -F, '$2+0<128 {print $1}')
    if (( $(printf '%s\n' "${gpu[@]}"|grep -c '[0-9]') == 0 ));then echo 'No idle Train GPU'; exit 20;fi
    WORK="$X/combined" OUT="$FOUT/combined" "$p" -B -u "$SRC/floating.py" "rescue-$name-${SESSION_SUFFIX:-a}" --extra "$name" --gpus "${gpu[@]}"
    nice -n 13 "$p" -B -u "$SRC/recover.py" "$name" 34
  fi
  if [[ -f "$WORK/extra/$name/unresolved.json" ]];then
    nice -n 13 "$p" -B -u "$SRC/local_refine.py" "$name" 29
  fi
  echo "COMPLETED $name $start $end"
done
