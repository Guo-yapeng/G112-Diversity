set -eu
source /root/v2_lab_1220_a/phase95.sh;cd "$G95";exec 8>>pack.lock;flock -n 8 || exit 73
trap 'rc=$?;echo "$(date -Is) result=$rc"' EXIT
sha256sum -c release.sha256 --quiet;test -s Random/receipt.json;test -s "$G88/TestFull/evidence.json";test -s "$G90/TestFull/verify.json";nice -n 9 env OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 "$PY" -u release95.py "$1"
