set -eu
source /root/v2_lab_1220_a/phase112.sh;cd "$G112";exec 8>>pack.lock;flock -n 8 || exit 73;trap 'rc=$?;echo "$(date -Is) result=$rc"' EXIT
sha256sum -c release.sha256 --quiet; nice -n 7 "$PY" -u release112.py priors
