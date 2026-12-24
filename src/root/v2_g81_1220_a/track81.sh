set -euo pipefail
source /root/v2_lab_1220_a/phase81.sh;cd "$G81";exec 8>>scan.lock;flock -n 8 || exit 73
trap 'rc=$?;echo "$(date -Is) result=$rc"' EXIT
for tag in Hard Distribution Random;do
  sha256sum -c scan.sha256 --quiet;echo "$(date -Is) tracks $tag";nice -n 8 "$PY" -u scan81.py "$tag";test -s "${tag}_tracks.json"
done
