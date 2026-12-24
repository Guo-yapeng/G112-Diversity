set -euo pipefail
source /root/v2_lab_1220_a/phase83.sh;cd "$G83";exec 8>>run.lock;flock -n 8 || exit 73
trap 'rc=$?;echo "$(date -Is) result=$rc"' EXIT
for tag in "$@";do
  sha256sum -c frozen.sha256 --quiet;echo "$(date -Is) $tag train";env -u CUDA_VISIBLE_DEVICES "$PY" -u train83.py "$tag" >>"$tag.log" 2>&1; test -s "$tag/fit.json";echo "$(date -Is) $tag trained"
  if test -s predict.sha256; then sha256sum -c predict.sha256 --quiet;env -u CUDA_VISIBLE_DEVICES "$PY" -u predict83.py "$tag" >>"$tag.predict.log" 2>&1;test -s "$tag/views.json";echo "$(date -Is) $tag predicted";fi
done
