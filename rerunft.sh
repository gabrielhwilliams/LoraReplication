#!/usr/bin/env bash
set -e

export HF_HOME=/tmp/ghw8073/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p /tmp/ghw8073/logs_glue_rerun /tmp/ghw8073/results_glue_rerun

CUDA_VISIBLE_DEVICES=16 python -u models/train_glue.py --task mrpc --mode full_ft --lr 2e-5 --epochs 5 --seed 42 --results_dir /tmp/ghw8073/results_glue_rerun > /tmp/ghw8073/logs_glue_rerun/mrpc_ft.log 2>&1 &
CUDA_VISIBLE_DEVICES=17 python -u models/train_glue.py --task cola --mode full_ft --lr 2e-5 --epochs 5 --seed 42 --results_dir /tmp/ghw8073/results_glue_rerun > /tmp/ghw8073/logs_glue_rerun/cola_ft.log 2>&1 &
CUDA_VISIBLE_DEVICES=18 python -u models/train_glue.py --task mnli --mode full_ft --lr 2e-5 --epochs 3 --seed 42 --results_dir /tmp/ghw8073/results_glue_rerun > /tmp/ghw8073/logs_glue_rerun/mnli_ft.log 2>&1 &

wait
cp /tmp/ghw8073/results_glue_rerun/*.json ~/681/LoraReplication/results/
echo "=== GLUE FULL_FT RERUNS COMPLETE ==="