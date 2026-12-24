set -euo pipefail
source /root/v2_lab_1220_a/phase81.sh;cd "$G81";exec 8>>eval.lock;flock -n 8 || exit 73
trap 'rc=$?;echo "$(date -Is) result=$rc"' EXIT
for tag in Distribution Hard Random;do
  sha256sum -c frozen.sha256 --quiet;echo "$(date -Is) eval $tag";nice -n 8 "$PY" -u combine81.py "$tag" >> "$tag.eval.log" 2>&1;test -s "$tag/receipt.json"
done
test -s Route/receipt.json
