set -eu
source /root/v2_lab_1220_a/phase88.sh;cd "$G88";exec 8>>run.lock;flock -n 8 || exit 73
trap 'rc=$?;echo "$(date -Is) result=$rc"' EXIT
for tag in "$@";do
 echo "$(date -Is) waiting $tag";while ! test -s "$G83/$tag/views.json";do if flock -n "$G83/run.lock" true && flock -n "$G83/continuation.lock" true;then test -s "$G83/$tag/views.json" || exit 74;fi;sleep 12;done
 sha256sum -c frozen.sha256 --quiet;echo "$(date -Is) eval $tag";nice -n 11 "$PY" -u vote88.py "$tag" >> "$tag.eval.log" 2>&1;test -s "$tag/evidence.json";if [ "$tag" != TestFull ];then test -s "$tag/receipt.json";fi
done
