#!/usr/bin/env bash
set -e

export HF_HOME=/tmp/ghw8073/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p /tmp/ghw8073/logs_qwen /tmp/ghw8073/results_qwen ~/681/LoraReplication/results

CUDA_VISIBLE_DEVICES=16 python -u models/train_qwen.py --mode lora --targets q_proj v_proj --r 16 --alpha 32 --batch_size 1 --grad_accum 16 > /tmp/ghw8073/logs_qwen/qwen_qv_r16.log 2>&1 &
CUDA_VISIBLE_DEVICES=17 python -u models/train_qwen.py --mode lora --targets q_proj k_proj v_proj o_proj gate_proj up_proj down_proj --r 8 --alpha 16 --batch_size 1 --grad_accum 16 > /tmp/ghw8073/logs_qwen/qwen_all_r8.log 2>&1 &
CUDA_VISIBLE_DEVICES=18 python -u models/train_qwen.py --mode lora --targets q_proj k_proj v_proj o_proj gate_proj up_proj down_proj --r 4 --alpha 8 --batch_size 1 --grad_accum 16 > /tmp/ghw8073/logs_qwen/qwen_all_r4.log 2>&1 &
CUDA_VISIBLE_DEVICES=19 python -u models/train_qwen.py --mode lora --targets q_proj k_proj v_proj o_proj gate_proj up_proj down_proj --r 32 --alpha 64 --batch_size 1 --grad_accum 16 > /tmp/ghw8073/logs_qwen/qwen_all_r32.log 2>&1 &
CUDA_VISIBLE_DEVICES=20 python -u models/train_qwen.py --mode full_ft --lr 2e-5 --batch_size 1 --grad_accum 16 > /tmp/ghw8073/logs_qwen/qwen_full_ft.log 2>&1 &

wait
cp /tmp/ghw8073/results_qwen/*.json ~/681/LoraReplication/results/
cp /tmp/ghw8073/results_qwen/*.pt ~/681/LoraReplication/results/
echo "=== PHASE 5 (ALL 5 QWEN RUNS) COMPLETE ==="