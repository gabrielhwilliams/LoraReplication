#!/usr/bin/env bash
set -e

export HF_HOME=/tmp/ghw8073/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p /tmp/ghw8073/logs_e2e /tmp/ghw8073/results_e2e ~/681/LoraReplication/results

CUDA_VISIBLE_DEVICES=17 python -u models/train_e2e.py --model openai-community/gpt2-medium --mode lora --r 4 --alpha 32 > /tmp/ghw8073/logs_e2e/gpt2m_lora.log 2>&1 &
CUDA_VISIBLE_DEVICES=18 python -u models/train_e2e.py --model openai-community/gpt2-large --mode full_ft > /tmp/ghw8073/logs_e2e/gpt2l_ft.log 2>&1 &
CUDA_VISIBLE_DEVICES=19 python -u models/train_e2e.py --model openai-community/gpt2-large --mode lora --r 4 --alpha 32 > /tmp/ghw8073/logs_e2e/gpt2l_lora.log 2>&1 &

(
  while kill -0 1810017 2>/dev/null; do sleep 30; done
  CUDA_VISIBLE_DEVICES=16 python -u models/train_e2e.py --model openai-community/gpt2-medium --mode full_ft > /tmp/ghw8073/logs_e2e/gpt2m_ft.log 2>&1
) &

wait
cp /tmp/ghw8073/results_e2e/*.json ~/681/LoraReplication/results/
cp /tmp/ghw8073/results_e2e/*.pt ~/681/LoraReplication/results/
echo "=== PHASE 4 (E2E NLG) COMPLETE ==="