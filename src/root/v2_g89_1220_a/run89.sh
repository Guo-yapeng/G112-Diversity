set -eu
source /root/v2_lab_1220_a/phase89.sh;cd "$G89";exec 8>>run.lock;flock -n 8 || exit 73
trap 'rc=$?;echo "$(date -Is) result=$rc"' EXIT
for tag in "$@";do
 echo "$(date -Is) waiting $tag";while ! test -s "$G88/$tag/receipt.json";do if flock -n "$G88/run.lock" true;then test -s "$G88/$tag/receipt.json" || exit 74;fi;sleep 15;done
 sha256sum -c frozen.sha256 --quiet;echo "$(date -Is) eval $tag";nice -n 10 env OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 "$PY" -u calibrate89.py "$tag" >> "$tag.eval.log" 2>&1;test -s "$tag/receipt.json"
done
