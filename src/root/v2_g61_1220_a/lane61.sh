#!/bin/bash
set -euo pipefail
source /root/v2_g61_1220_a/env61.sh
exec 9>lane.lock; flock -n 9 || exit 73
trap 'echo "$(date -Is) exit=$?"' EXIT
sha256sum -c frozen.sha256
for job in Distribution_A Hard_A Route_A Route_B Random_A Distribution_B Random_B Hard_B; do
  kind=${job%_*}; phase=${job#*_}; test ! -f "$job/receipt.json" || continue
  root=$G59; src=$kind
  if test "$phase" = B; then root=$G58; if test "$kind" = Route; then src=Route_TF32; fi; fi
  echo "$(date -Is) awaiting $job from $root/$src"
  until test -s "$root/$src/receipt.json"; do
    if flock -n "$root/lane.lock" true && ! test -s "$root/$src/receipt.json"; then echo "upstream offline: $root"; exit 76; fi
    sleep 30
  done
  echo "$(date -Is) launch $job"; nice -n 13 "$PY" mix61.py "$kind" "$phase" >>"$job.log" 2>&1
  echo "$(date -Is) completed $job"
done
