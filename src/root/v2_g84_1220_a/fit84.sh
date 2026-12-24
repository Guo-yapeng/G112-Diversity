set -euo pipefail
source /root/v2_lab_1220_a/phase84.sh;cd "$G84";exec 8>>fit.lock;flock -n 8 || exit 73
trap 'rc=$?;echo "$(date -Is) result=$rc"' EXIT
for tag in "$@";do
  sha256sum -c fit.sha256 --quiet;echo "$(date -Is) $tag fit";nice -n 12 env OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 "$PY" -u visual84.py "$tag" >>"$tag.fit.log" 2>&1;test -s "$tag/query.json";echo "$(date -Is) $tag predicted"
done
