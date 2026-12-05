import torch
from transformers import AutoModelForSequenceClassification, AutoModelForCausalLM
from lora import apply_lora, LoRALinear
import torch.nn as nn

def print_trainable_params(model: nn.Module):
    lora_only = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(
        f"LoRA params: {lora_only:,} | "
        f"Total trainable: {trainable:,} / {total:,} ({100 * trainable / total:.4f}%)"
    )

roberta = AutoModelForSequenceClassification.from_pretrained(
    "FacebookAI/roberta-large", num_labels=2, dtype=torch.bfloat16
).to("cuda")
roberta = apply_lora(roberta, target_modules=["query", "value"], r=8, alpha=16)
print_trainable_params(roberta)

gpt2 = AutoModelForCausalLM.from_pretrained(
    "openai-community/gpt2-large", dtype=torch.bfloat16
).to("cuda")
gpt2 = apply_lora(gpt2, target_modules=["c_attn"], r=4, alpha=32)
print_trainable_params(gpt2)

optimizer = torch.optim.AdamW(
    [p for p in roberta.parameters() if p.requires_grad],
    lr=3e-4,
    weight_decay=0.01,
)