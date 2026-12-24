set -eu
source /root/v2_lab_1220_a/phase86.sh;cd "$G86";exec 8>>eval.lock;flock -n 8 || exit 73
trap 'rc=$?;echo "$(date -Is) result=$rc"' EXIT
for tag in "$@";do
 echo "$(date -Is) waiting on $tag";while ! test -s "$G83/$tag/views.json";do if flock -n "$G83/run.lock" true;then test -s "$G83/$tag/views.json" || exit 74;fi;sleep 6;done
 sha256sum -c frozen.sha256 --quiet;echo "$(date -Is) eval $tag";nice -n 8 "$PY" -u focus86.py "$tag" >> "$tag.eval.log" 2>&1;test -s "$tag/receipt.json";if [ "$tag" = Hard ];then test -s Route/receipt.json;fi
done
