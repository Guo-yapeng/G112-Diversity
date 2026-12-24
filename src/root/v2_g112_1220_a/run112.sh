set -eu
source /root/v2_lab_1220_a/phase112.sh;cd "$G112";exec 8>>run.lock;flock -n 8 || exit 73;trap 'rc=$?;echo "$(date -Is) result=$rc"' EXIT
for tag in "$@";do
 sha256sum -c frozen.sha256 --quiet;echo "$(date -Is) eval $tag";nice -n 10 "$PY" -u mixture112.py "$tag" >>"$tag.eval.log" 2>&1;test -s "$tag/receipt.json"
done
