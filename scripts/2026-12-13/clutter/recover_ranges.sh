#!/usr/bin/env bash
# Each triple is one immutable range of already completed baseline scene IDs.
set -eu -o pipefail
while (( $# )); do
  name=$1; start=$2; end=$3; shift 3
  if [[ ! -f "$OUT/receipts/$name-recovery.json" ]]; then
      bash "$SRC/extra.sh" "$name" "$start" "$end"
  fi
  if [[ -f "$WORK/extra/$name/unresolved.json" ]]; then
      nice -n 14 scripts/tools/python.sh -B -u "$SRC/local_refine.py" "$name" 10
  fi
  echo "COMPLETED $name $start $end"
done

