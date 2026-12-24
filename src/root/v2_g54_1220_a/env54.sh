source /root/v2_g53_1219_a/env53.sh
export G28=/root/v2_g28_1219_a G54=/root/v2_g54_1220_a
export W=/root/autodl-tmp/ML_test/v2_workspace
export CACHE54=$W/analysis_g54_1220
export PYTHONPATH="$G54:$W:$G53:$G52:$G51:$G50"
export TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
set -o pipefail
ulimit -c 0
cd "$G54"
