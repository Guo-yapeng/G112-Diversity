export PY=/root/miniconda3/envs/mltest/bin/python
export G50=/root/v2_g50_1219_a
export OUT=/root/autodl-tmp/ML_test/v2_workspace/analysis_g50_1219
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
umask 077
cd "$G50"
