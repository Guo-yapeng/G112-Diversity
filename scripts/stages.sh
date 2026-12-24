#!/usr/bin/env bash
# Explicit steps only. No uploads, old queues, cleanup, or hidden background jobs.
set -euo pipefail
umask 077
PKG=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
PY=${PYTHON:-python}
[[ -f /root/.g112-reproduction-v1 && ! -e /root/.g112-stopped ]] || { echo 'Requires a fresh isolated /root made by init_run.py' >&2; exit 2; }
export PY W=/root/autodl-tmp/ML_test/v2_workspace LAB=/root/v2_lab_1220_a
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export SPRINT_END_UTC=$("$PY" -c 'import datetime as d;print((d.datetime.now(d.timezone.utc)+d.timedelta(days=7)).isoformat())')
export PYTHONPATH="$W" OUT="$W/analysis_g50_1219"
for n in 28 29 31 32 36 38 40 43 44 45 46 47 48 49 50 51 52 53; do
    d="/root/v2_g${n}_1219_a"; if [[ $n == 32 ]];then d=/root/v2_g32_1219_b;fi
    export "G$n=$d";export PYTHONPATH="$d:$PYTHONPATH"
done
export SUB36=/root/v2_g36_submit_1219_a
for n in {54..113}; do
    d="/root/v2_g${n}_1220_a";export "G$n=$d" "CACHE$n=$W/analysis_g${n}_1220";export PYTHONPATH="$d:$PYTHONPATH"
done
# The container must expose exactly one GPU. Historical CPU jobs expect an empty CUDA mask.
export CUDA_VISIBLE_DEVICES=''
work=/root/G112_generated
cpu() { "$PY" -B -u "$PKG/scripts/upstream.py" "$1" "$work"; }
gpu() { env -u CUDA_VISIBLE_DEVICES "$PY" -B -u "$@"; }
cd "$W"
case "${1:-help}" in
  data) "$PY" -B -I "$PKG/scripts/build_v2.py" --datasets "$W/../datasets" --workspace "$W" ;;
  model) "$PY" -B -I "$PKG/scripts/check_model.py" "$G28/model.safetensors" ;;
  fold) gpu g28_probe.py 8 probe8; gpu g28_train.py 12; gpu g28_train.py 24 --resume ;;
  full) gpu g29_train.py probe; gpu g29_train.py 20 ;;
  bind-new|bind-history) "$PY" -B -I "$PKG/scripts/init_run.py" "$1" /root ;;
  crops) gpu "$G43/data43.py" ;;
  views) gpu "$G45/infer45.py" ;;
  highres) gpu "$G47/train47.py" --stage val --micro 4 --width 2048 --epochs 2
      gpu "$G47/train47.py" --stage val --micro 4 --width 2048 --epochs 4 --resume
      gpu "$G47/train47.py" --stage val --micro 4 --width 2048 --epochs 4 --infer --test ;;
  focus) gpu "$G83/train83.py" TestFull; gpu "$G83/predict83.py" TestFull ;;
  queries) gpu "$PKG/scripts/queries.py" ;;
  motion) [[ ! -e "$G38/gray.npy" && ! -e "$G38/gallery.npz" ]] || { echo 'Use a fresh working tree' >&2;exit 1; }
      "$PY" -B -u "$G38/gallery.py"; "$PY" -B -u "$G55/flow55.py" ;;
  calibration) export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2;cpu calibration ;;
  ranks|foreground|memory) cpu "$1" ;;
  appearance) export OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3;cpu appearance ;;
  export) shift; "$PY" -I -B -u "$PKG/scripts/replay.py" --inputs "$work" --output "$work/results.zip" "$@" ;;
  *) echo 'Read docs/07_完整复现教程.md. Pass exactly one stage: data model fold full bind-new crops views highres focus queries motion calibration ranks foreground memory appearance export' ;;
esac
