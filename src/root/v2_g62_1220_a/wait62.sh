#!/bin/bash
set -euo pipefail
source /root/v2_g62_1220_a/env62.sh
exec 9>lane.lock;flock -n 9 || exit 73
trap 'rc=$?; echo "$(date -Is) result=$rc"' EXIT
sha256sum -c frozen.sha256
if ! test -s Hard_TF32/receipt.json; then echo "$(date -Is) launch Hard_TF32";nice -n 13 "$PY" run62.py Hard --dev >>dev.log 2>&1; fi
for tag in Distribution Random Hard; do
  test ! -f "$tag/receipt.json" || continue
  echo "$(date -Is) awaiting $tag"
  until test -s "$G61/appearance/${tag}_B/receipt.json"; do
    if flock -n "$G61/lane.lock" true && ! test -s "$G61/appearance/${tag}_B/receipt.json"; then echo 'G61 offline';exit 76; fi
    sleep 30
  done
  echo "$(date -Is) launch $tag"; nice -n 13 "$PY" run62.py "$tag" >>"$tag.log" 2>&1
  test -s "$tag/receipt.json";echo "$(date -Is) completed $tag"
done
