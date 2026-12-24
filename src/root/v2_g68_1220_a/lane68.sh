#!/bin/bash
set -euo pipefail
source /root/v2_g68_1220_a/env68.sh
exec 9>lane.lock;flock -n 9 || exit 73
trap 'rc=$?;echo "$(date -Is) result=$rc"' EXIT
sha256sum -c frozen.sha256
for tag in Hard Distribution TestFull Random;do
  if test "$tag" = TestFull;then test ! -s TestRoute_unlabeled.json || continue;elif test -s "$tag/receipt.json" && { test "$tag" != Hard || test -s Route/receipt.json; };then continue;fi
  if test "$tag" = Random;then
    echo "$(date -Is) await $tag"
    until test -s "$G67/Random/receipt.json";do if flock -n "$G67/lane.lock" true;then echo 'G67 offline';exit 76;fi;sleep 15;done
  fi
  echo "$(date -Is) launch $tag";nice -n 14 "$PY" local68.py "$tag" >>"$tag.log" 2>&1;echo "$(date -Is) completed $tag"
done
