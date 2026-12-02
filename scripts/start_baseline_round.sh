#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
mkdir -p artifacts/logs
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export HF_HOME=/root/autodl-tmp/cache/huggingface
export TORCH_HOME=/root/autodl-tmp/cache/torch
exec >> artifacts/logs/baseline_round_queue.log 2>&1
trap 'rc=$?; echo "$rc" > artifacts/logs/baseline_round_queue.status' EXIT
.venv-main/bin/python -m unittest discover -s tests -v
.venv-main/bin/python scripts/run_baseline_round.py
