from __future__ import annotations

import torch
from torch import nn


class ActionNormalizer(nn.Module):
    """Dataset-stat action normalization with tensor buffers."""

    def __init__(self, mean: torch.Tensor | float = 0.0, std: torch.Tensor | float = 1.0, eps: float = 1e-6):
        super().__init__()
        mean_t = torch.as_tensor(mean, dtype=torch.float32)
        std_t = torch.as_tensor(std, dtype=torch.float32).clamp_min(float(eps))
        self.register_buffer("mean", mean_t)
        self.register_buffer("std", std_t)

    def normalize(self, actions: torch.Tensor) -> torch.Tensor:
        return (actions - self.mean.to(device=actions.device, dtype=actions.dtype)) / self.std.to(
            device=actions.device, dtype=actions.dtype
        )

    def denormalize(self, actions_norm: torch.Tensor) -> torch.Tensor:
        return actions_norm * self.std.to(device=actions_norm.device, dtype=actions_norm.dtype) + self.mean.to(
            device=actions_norm.device, dtype=actions_norm.dtype
        )

