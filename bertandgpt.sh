#!/usr/bin/env bash
set -e

export HF_HOME=/tmp/ghw8073/hf_cache
export TORCH_HOME=/tmp/ghw8073/torch_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export USE_KERNELS=0
RESULTS_DIR=/tmp/ghw8073/results
LOG_DIR=/tmp/ghw8073/logs

mkdir -p "$RESULTS_DIR" "$LOG_DIR"

echo "=== [1/5] Phase 1A: MRPC (Full FT + Multi-Seed LoRA r=8) ==="
CUDA_VISIBLE_DEVICES=16 python models/train_glue.py --task mrpc --mode full_ft --lr 1e-5 --epochs 15 --seed 42 --results_dir "$RESULTS_DIR" > "$LOG_DIR/mrpc_ft_s42.log" 2>&1 &
CUDA_VISIBLE_DEVICES=17 python models/train_glue.py --task mrpc --mode lora --r 8 --epochs 15 --seed 42 --results_dir "$RESULTS_DIR" > "$LOG_DIR/mrpc_r8_s42.log" 2>&1 &
CUDA_VISIBLE_DEVICES=18 python models/train_glue.py --task mrpc --mode lora --r 8 --epochs 15 --seed 43 --results_dir "$RESULTS_DIR" > "$LOG_DIR/mrpc_r8_s43.log" 2>&1 &
CUDA_VISIBLE_DEVICES=19 python models/train_glue.py --task mrpc --mode lora --r 8 --epochs 15 --seed 44 --results_dir "$RESULTS_DIR" > "$LOG_DIR/mrpc_r8_s44.log" 2>&1 &
wait

echo "=== [2/5] Phase 1B: CoLA (Full FT + Multi-Seed LoRA r=8) ==="
CUDA_VISIBLE_DEVICES=16 python models/train_glue.py --task cola --mode full_ft --lr 1e-5 --epochs 15 --seed 42 --results_dir "$RESULTS_DIR" > "$LOG_DIR/cola_ft_s42.log" 2>&1 &
CUDA_VISIBLE_DEVICES=17 python models/train_glue.py --task cola --mode lora --r 8 --epochs 15 --seed 42 --results_dir "$RESULTS_DIR" > "$LOG_DIR/cola_r8_s42.log" 2>&1 &
CUDA_VISIBLE_DEVICES=18 python models/train_glue.py --task cola --mode lora --r 8 --epochs 15 --seed 43 --results_dir "$RESULTS_DIR" > "$LOG_DIR/cola_r8_s43.log" 2>&1 &
CUDA_VISIBLE_DEVICES=19 python models/train_glue.py --task cola --mode lora --r 8 --epochs 15 --seed 44 --results_dir "$RESULTS_DIR" > "$LOG_DIR/cola_r8_s44.log" 2>&1 &
wait

echo "=== [3/5] Phase 2: SST-2 (Full FT + Rank Sweep r=1, 2, 8) ==="
CUDA_VISIBLE_DEVICES=16 python models/train_glue.py --task sst2 --mode full_ft --lr 1e-5 --epochs 5 --seed 42 --results_dir "$RESULTS_DIR" > "$LOG_DIR/sst2_ft_s42.log" 2>&1 &
CUDA_VISIBLE_DEVICES=17 python models/train_glue.py --task sst2 --mode lora --r 1 --epochs 5 --seed 42 --results_dir "$RESULTS_DIR" > "$LOG_DIR/sst2_r1_s42.log" 2>&1 &
CUDA_VISIBLE_DEVICES=18 python models/train_glue.py --task sst2 --mode lora --r 2 --epochs 5 --seed 42 --results_dir "$RESULTS_DIR" > "$LOG_DIR/sst2_r2_s42.log" 2>&1 &
CUDA_VISIBLE_DEVICES=19 python models/train_glue.py --task sst2 --mode lora --r 8 --epochs 5 --seed 42 --results_dir "$RESULTS_DIR" > "$LOG_DIR/sst2_r8_s42.log" 2>&1 &
wait

echo "=== [4/5] Phase 3A: Target Module Ablation on SST-2 (~0.8M LoRA Budget) ==="
CUDA_VISIBLE_DEVICES=16 python models/train_glue.py --task sst2 --mode lora --targets query --r 16 --epochs 5 --seed 42 --results_dir "$RESULTS_DIR" > "$LOG_DIR/sst2_q_r16.log" 2>&1 &
CUDA_VISIBLE_DEVICES=17 python models/train_glue.py --task sst2 --mode lora --targets value --r 16 --epochs 5 --seed 42 --results_dir "$RESULTS_DIR" > "$LOG_DIR/sst2_v_r16.log" 2>&1 &
CUDA_VISIBLE_DEVICES=18 python models/train_glue.py --task sst2 --mode lora --targets query value --r 8 --epochs 5 --seed 42 --results_dir "$RESULTS_DIR" > "$LOG_DIR/sst2_qv_r8.log" 2>&1 &
CUDA_VISIBLE_DEVICES=19 python models/train_glue.py --task sst2 --mode lora --targets query key value dense --r 4 --epochs 5 --seed 42 --results_dir "$RESULTS_DIR" > "$LOG_DIR/sst2_qkvd_r4.log" 2>&1 &
wait

echo "=== [5/5] Phase 3B: MNLI (Full FT + Rank Sweep r=2, 8, 64) ==="
CUDA_VISIBLE_DEVICES=16 python models/train_glue.py --task mnli --mode full_ft --lr 1e-5 --epochs 3 --seed 42 --results_dir "$RESULTS_DIR" > "$LOG_DIR/mnli_ft_s42.log" 2>&1 &
CUDA_VISIBLE_DEVICES=17 python models/train_glue.py --task mnli --mode lora --r 2 --epochs 3 --seed 42 --results_dir "$RESULTS_DIR" > "$LOG_DIR/mnli_r2_s42.log" 2>&1 &
CUDA_VISIBLE_DEVICES=18 python models/train_glue.py --task mnli --mode lora --r 8 --epochs 3 --seed 42 --results_dir "$RESULTS_DIR" > "$LOG_DIR/mnli_r8_s42.log" 2>&1 &
CUDA_VISIBLE_DEVICES=19 python models/train_glue.py --task mnli --mode lora --r 64 --epochs 3 --seed 42 --results_dir "$RESULTS_DIR" > "$LOG_DIR/mnli_r64_s42.log" 2>&1 &
wait

# Copy all JSON summaries (~30 KB) and the two MNLI SVD checkpoints (~35 MB) back to /home safely
mkdir -p ~/681/LoraReplication/results
cp "$RESULTS_DIR"/*.json ~/681/LoraReplication/results/
cp "$RESULTS_DIR"/mnli_lora_qv_r8_s42_adapter.pt ~/681/LoraReplication/results/
cp "$RESULTS_DIR"/mnli_lora_qv_r64_s42_adapter.pt ~/681/LoraReplication/results/
echo "=== ALL PHASES (1, 2, AND 3) COMPLETE ==="