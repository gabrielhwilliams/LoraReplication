# LoRA Replication — Aggregated Experimental Tables

## 1. GLUE Benchmark (RoBERTa-Large, 355M)

| Run ID | Task | Mode | Targets | Rank ($r$) | Trainable Params | Peak VRAM (MB) | Best Score |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `mnli_full_ft_all_r8_s42` | MNLI | full_ft | `all` | - | 355,362,819 | 8753.0 | **90.20%** |
| `mnli_lora_qv_r2_s42` | MNLI | lora | `query,value` | 2 | 1,249,283 | 1906.3 | **89.98%** |
| `mnli_lora_qv_r8_s42` | MNLI | lora | `query,value` | 8 | 1,839,107 | 1911.9 | **90.01%** |
| `mnli_lora_qv_r64_s42` | MNLI | lora | `query,value` | 64 | 7,344,131 | 1964.4 | **90.14%** |
| `mrpc_full_ft_all_r8_s42` | MRPC | full_ft | `all` | - | 355,361,794 | 8152.7 | **88.97%** |
| `mrpc_lora_qv_r8_s42` | MRPC | lora | `query,value` | 8 | 1,838,082 | 1711.9 | **90.69%** |
| `mrpc_lora_qv_r8_s43` | MRPC | lora | `query,value` | 8 | 1,838,082 | 1713.9 | **89.95%** |
| `mrpc_lora_qv_r8_s44` | MRPC | lora | `query,value` | 8 | 1,838,082 | 1711.1 | **91.18%** |
| `cola_full_ft_all_r8_s42` | COLA | full_ft | `all` | - | 355,361,794 | 6826.5 | **0.6381** |
| `cola_lora_qv_r8_s42` | COLA | lora | `query,value` | 8 | 1,838,082 | 1163.7 | **0.6652** |
| `cola_lora_qv_r8_s43` | COLA | lora | `query,value` | 8 | 1,838,082 | 1163.7 | **0.6700** |
| `cola_lora_qv_r8_s44` | COLA | lora | `query,value` | 8 | 1,838,082 | 1163.7 | **0.6579** |
| `sst2_full_ft_all_r8_s42` | SST2 | full_ft | `all` | - | 355,361,794 | 3643.4 | **94.72%** |
| `sst2_lora_qv_r1_s42` | SST2 | lora | `query,value` | 1 | 1,149,954 | 1333.8 | **96.10%** |
| `sst2_lora_qv_r2_s42` | SST2 | lora | `query,value` | 2 | 1,248,258 | 1334.6 | **95.53%** |
| `sst2_lora_qv_r8_s42` | SST2 | lora | `query,value` | 8 | 1,838,082 | 1339.7 | **95.87%** |
| `sst2_lora_q_r16_s42` | SST2 | lora | `query` | 16 | 1,838,082 | 1339.7 | **95.18%** |
| `sst2_lora_v_r16_s42` | SST2 | lora | `value` | 16 | 1,838,082 | 1339.7 | **95.64%** |
| `sst2_lora_qkvd_r4_s42` | SST2 | lora | `query,key,value,dense` | 4 | 2,829,314 | 1599.3 | **96.22%** |

*3-Seed LoRA Means ($r=8$, seeds 42/43/44):* **MRPC** = `90.60% ± 0.50%`, **CoLA** = `0.6644 ± 0.0050`.

## 2. E2E NLG Challenge (GPT-2 Medium & Large)

| Run ID | Model | Mode | Rank ($r$) | Trainable Params | Peak VRAM (MB) | Best Score |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `e2e_gpt2-medium_full_ft_all_r4_s42` | GPT-2 Medium (355M) | full_ft | - | 354,823,168 | 4839.3 | **35.30** |
| `e2e_gpt2-medium_lora_c_attn_r4_s42` | GPT-2 Medium (355M) | lora | 4 | 393,216 | 2574.7 | **36.25** |
| `e2e_gpt2-large_full_ft_all_r4_s42` | GPT-2 Large (774M) | full_ft | - | 774,030,080 | 9341.6 | **37.85** |
| `e2e_gpt2-large_lora_c_attn_r4_s42` | GPT-2 Large (774M) | lora | 4 | 737,280 | 4612.9 | **37.37** |

## 3. Modern Architecture Scaling & Target Ablation (Qwen2.5-3B on GSM8K)

| Run ID | Mode | Target Modules | Rank ($r$) | Trainable Params (% Total) | Peak VRAM (MB) | GSM8K Acc. |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `qwen2.5-3b_full_ft_all_r8_s42` | full_ft | `all` | - | 2,774,773,760 (89.92%) | 12171.5 | **68.20%** |
| `qwen2.5-3b_lora_qv_r16_s42` | lora | `q_proj,v_proj` | 16 | 3,686,400 (0.12%) | 6896.9 | **65.60%** |
| `qwen2.5-3b_lora_qkvogateupdown_r4_s42` | lora | `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj` | 4 | 7,483,392 (0.24%) | 6925.8 | **67.00%** |
| `qwen2.5-3b_lora_qkvogateupdown_r8_s42` | lora | `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj` | 8 | 14,966,784 (0.48%) | 6982.9 | **67.20%** |
| `qwen2.5-3b_lora_qkvogateupdown_r32_s42` | lora | `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj` | 32 | 59,867,136 (1.90%) | 7325.5 | **65.40%** |
