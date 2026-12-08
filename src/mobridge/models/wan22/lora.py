"""Opt-in VideoDiT LoRA with unchanged base weight/bias checkpoint keys."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    def __init__(self, linear: nn.Linear, *, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        if rank <= 0 or not math.isfinite(alpha) or alpha <= 0 or not 0 <= dropout < 1:
            raise ValueError("LoRA requires rank>0, finite alpha>0, and dropout in [0,1)")
        self.in_features, self.out_features = linear.in_features, linear.out_features
        # Reuse Parameters: allocating another 14B-sized base is unnecessary.
        self.weight, self.bias = linear.weight, linear.bias
        self.rank, self.alpha = int(rank), float(alpha)
        self.scaling = self.alpha / self.rank
        self.dropout = nn.Dropout(float(dropout))
        self.lora_A = nn.Parameter(linear.weight.new_empty((self.rank, self.in_features)))
        self.lora_B = nn.Parameter(linear.weight.new_zeros((self.out_features, self.rank)))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)

    def forward(self, x):
        base = F.linear(x, self.weight, self.bias)
        update = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
        return base + self.scaling * update


VIDEO_LORA_TARGETS = (
    "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
    "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o",
    "cross_attn.k_img", "cross_attn.v_img", "ffn.0", "ffn.2",
)


def inject_video_lora(video_expert, *, rank=32, alpha=32.0, dropout=0.0, enabled=True):
    """Adapt only block attention/FFN linears, never external MoT control layers."""
    if not enabled:
        return {"targets": [], "parameters": 0}
    targets = []
    native_i2v = bool(getattr(video_expert, "has_image_input", False))
    for index, block in enumerate(video_expert.blocks):
        for path in VIDEO_LORA_TARGETS:
            if path in ("cross_attn.k_img", "cross_attn.v_img") and not native_i2v:
                continue
            parent_name, leaf = path.rsplit(".", 1)
            parent = block.get_submodule(parent_name)
            linear = getattr(parent, leaf)
            if isinstance(linear, LoRALinear):
                if (linear.rank, linear.alpha, linear.dropout.p) != (int(rank), float(alpha), float(dropout)):
                    raise ValueError(f"Existing LoRA configuration differs at blocks.{index}.{path}")
            elif isinstance(linear, nn.Linear):
                setattr(parent, leaf, LoRALinear(linear, rank=int(rank), alpha=float(alpha), dropout=float(dropout)))
            else:
                raise TypeError(f"Expected Linear at blocks.{index}.{path}, found {type(linear)}")
            targets.append(f"blocks.{index}.{path}")
    configure_video_lora_trainable(video_expert)
    count = sum(parameter.numel() for parameter in video_expert.parameters() if parameter.requires_grad)
    return {"targets": targets, "parameters": count}


def configure_video_lora_trainable(video_expert, *, enabled=True):
    """Reapply after parent trainability setup, resume, and eval restoration."""
    if not enabled:
        return
    adapters = [module for module in video_expert.modules() if isinstance(module, LoRALinear)]
    if not adapters:
        raise ValueError("Video LoRA is enabled but no adapters were installed")
    video_expert.requires_grad_(False)
    for module in adapters:
        module.lora_A.requires_grad_(True)
        module.lora_B.requires_grad_(True)
    # Opt-in state injection has only head-wise gates, not another set of
    # projections. Keep these trainable across eval/train and resume setup.
    for block in video_expert.blocks:
        gate = getattr(block.cross_attn, "state_gate", None)
        if gate is not None:
            gate.requires_grad_(True)


@torch.no_grad()
def merge_video_lora(video_expert) -> int:
    """Merge LoRALinear adapters into base nn.Linear weights in-place for faster inference."""
    merged = 0
    for block in video_expert.blocks:
        for path in VIDEO_LORA_TARGETS:
            parent_name, leaf = path.rsplit(".", 1)
            parent = block.get_submodule(parent_name)
            mod = getattr(parent, leaf, None)
            if not isinstance(mod, LoRALinear):
                continue
            delta = (mod.lora_B.float() @ mod.lora_A.float()).mul_(mod.scaling).to(mod.weight.dtype)
            mod.weight.data.add_(delta)
            linear = nn.Linear(mod.in_features, mod.out_features, bias=mod.bias is not None, device="meta")
            linear.weight = mod.weight
            linear.bias = mod.bias
            setattr(parent, leaf, linear)
            merged += 1
    return merged
