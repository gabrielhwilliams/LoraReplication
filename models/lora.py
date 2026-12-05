import math
import torch
import torch.nn as nn
from transformers.pytorch_utils import Conv1D

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.r = r
        self.alpha = alpha
        self.scale = alpha / r

        if isinstance(base, nn.Linear):
            in_features, out_features = base.in_features, base.out_features
        elif isinstance(base, Conv1D):
            in_features, out_features = base.weight.shape[0], base.weight.shape[1]
        else:
            raise TypeError(f"Unsupported layer type: {type(base)}")

        factory_kwargs = {"device": base.weight.device, "dtype": base.weight.dtype}
        self.lora_A = nn.Parameter(torch.empty((r, in_features), **factory_kwargs))
        self.lora_B = nn.Parameter(torch.zeros((out_features, r), **factory_kwargs))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_A.T @ self.lora_B.T) * self.scale

    def delta(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A) * self.scale

def apply_lora(model: nn.Module, target_modules: list[str], r: int = 8, alpha: int = 16):
    model.requires_grad_(False)

    replacements = []
    for name, module in model.named_modules():
        if any(name.endswith(target) for target in target_modules):
            replacements.append((name, module))

    for name, module in replacements:
        parent_name, child_name = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        setattr(parent, child_name, LoRALinear(module, r=r, alpha=alpha))
        
    for name, param in model.named_parameters():
        if "classifier" in name or "score" in name:
            param.requires_grad = True

    return model