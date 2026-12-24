set -euo pipefail
source /root/v2_lab_1220_a/phase90.sh;cd "$G90";exec 8>>run.lock;flock -n 8 || exit 73
trap 'rc=$?;echo "$(date -Is) result=$rc"' EXIT
for tag in "$@";do
 sha256sum -c frozen.sha256 --quiet;echo "$(date -Is) $tag";nice -n 13 env OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 "$PY" -u verify90.py "$tag" >> "$tag.log" 2>&1;test -s "$tag/verify.json";if [ "$tag" != TestFull ];then test -s "$tag/receipt.json";fi
done
