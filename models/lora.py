import math
import torch
import torch.nn as nn
from transformers.pytorch_utils import Conv1D


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Module, r: int = 8, alpha: int = 16, dropout: float = 0.05):
        super().__init__()
        self.base = base
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        if isinstance(base, Conv1D):
            in_features, out_features = base.weight.shape
        elif isinstance(base, nn.Linear):
            out_features, in_features = base.weight.shape
        else:
            raise TypeError(f"Unsupported layer type for LoRA: {type(base)}")

        device = base.weight.device
        dtype = base.weight.dtype

        self.lora_A = nn.Parameter(torch.empty((r, in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((out_features, r), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = (self.drop(x) @ self.lora_A.T @ self.lora_B.T) * self.scaling
        return base_out + lora_out

    def delta(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A) * self.scaling


def apply_lora(
    model: nn.Module,
    target_modules=("query", "value"),
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.05,
    unfreeze_head: bool = True,
) -> nn.Module:
    for p in model.parameters():
        p.requires_grad = False

    for name, module in list(model.named_modules()):
        if isinstance(module, (nn.Linear, Conv1D)) and any(name.endswith(t) for t in target_modules):
            parent_name, child_name = name.rsplit(".", 1) if "." in name else ("", name)
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, child_name, LoRALinear(module, r=r, alpha=alpha, dropout=dropout))

    if unfreeze_head:
        for name, p in model.named_parameters():
            if any(k in name for k in ("classifier", "score")):
                p.requires_grad = True

    return model