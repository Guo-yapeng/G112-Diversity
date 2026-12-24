set -eu
source /root/v2_lab_1220_a/phase93.sh;cd "$G93";exec 8>>run.lock;flock -n 8 || exit 73
trap 'rc=$?;echo "$(date -Is) result=$rc"' EXIT
for tag in "$@";do
 echo "$(date -Is) waiting $tag";while ! test -s "$G89/$tag/receipt.json";do if flock -n "$G89/run.lock" true;then test -s "$G89/$tag/receipt.json" || exit 74;fi;sleep 17;done
 sha256sum -c frozen.sha256 --quiet;echo "$(date -Is) eval $tag";nice -n 11 env OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 "$PY" -u guided93.py "$tag" >>"$tag.eval.log" 2>&1;test -s "$tag/receipt.json"
done
