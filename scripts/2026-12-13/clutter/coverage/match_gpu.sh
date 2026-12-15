#!/usr/bin/env bash
# Every guarded request serves one pair. The two arms have identical candidate indices.
set -euo pipefail
p=scripts/tools/python.sh
export CLUTTER_TEAM="$(dirname "$DATA")" COVERAGE=1 STAGE="$VOL" RELEASE="$V2"
name=$1
start=$2
end=$3
if [[ ! -f "$WORK/extra/$name/jobs.json" ]];then
  nice -n 12 "$p" -B -u "$EXP/paired_extra.py" "$name" "$start" "$end"
fi
mapfile -t gpu < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits|awk -F, '$2+0<128 {print $1}')
if (( ${#gpu[@]} == 0 ));then echo 'No idle Train GPU';exit 20;fi
WORK="$X/combined" OUT="$FOUT/combined" "$p" -B -u "$SRC/floating.py" "paired-$name-${SESSION_SUFFIX:-a}" --extra "$name" --gpus "${gpu[@]}"
echo "GENERATED $name $start $end"
