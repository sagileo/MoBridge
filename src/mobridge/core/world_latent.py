from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn


WORLD_LATENT_NORMALIZATION_VERSION = "world_latent_per_dim_v1"
LATENT_PREDICTION_EMA_VERSION = "online_world_latent_ema_v1"


class OnlineWorldLatentEMANormalizer(nn.Module):
    """Distributed FP32 EMA statistics for a moving world-latent target."""

    def __init__(self, dim: int, *, decay: float = 0.999, eps: float = 1.0e-6):
        super().__init__()
        self.dim = int(dim)
        self.decay = float(decay)
        self.eps = float(eps)
        if self.dim <= 0:
            raise ValueError(f"World-latent dim must be positive, got {self.dim}")
        if not 0.0 <= self.decay < 1.0:
            raise ValueError(f"EMA decay must be in [0,1), got {self.decay}")
        if self.eps <= 0.0:
            raise ValueError(f"EMA eps must be positive, got {self.eps}")
        self.register_buffer("mean", torch.zeros(self.dim, dtype=torch.float32))
        self.register_buffer("variance", torch.ones(self.dim, dtype=torch.float32))
        self.register_buffer("update_count", torch.zeros((), dtype=torch.long))

    def _apply(self, fn):
        # Module-wide bf16/fp16 casts must not reduce the precision of moving
        # statistics. Device moves still apply through the parent method.
        super()._apply(fn)
        self.mean = self.mean.float()
        self.variance = self.variance.float()
        return self

    @torch.no_grad()
    def update(self, value: torch.Tensor) -> None:
        self._validate_value(value)
        if not self.training:
            return
        flat = value.detach().reshape(-1, self.dim).float()
        local_sum = flat.sum(dim=0)
        local_square_sum = flat.square().sum(dim=0)
        count = torch.tensor(float(flat.shape[0]), device=flat.device, dtype=torch.float32)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(local_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(local_square_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(count, op=dist.ReduceOp.SUM)
        count = count.clamp_min(1.0)
        batch_mean = local_sum / count
        batch_variance = (local_square_sum / count - batch_mean.square()).clamp_min(0.0)
        batch_mean = batch_mean.to(device=self.mean.device)
        batch_variance = batch_variance.to(device=self.variance.device)
        if int(self.update_count.item()) == 0:
            self.mean.copy_(batch_mean)
            self.variance.copy_(batch_variance)
        else:
            self.mean.lerp_(batch_mean, 1.0 - self.decay)
            self.variance.lerp_(batch_variance, 1.0 - self.decay)
        self.update_count.add_(1)

    def normalize(self, value: torch.Tensor) -> torch.Tensor:
        self._validate_value(value)
        mean = self.mean.to(device=value.device, dtype=value.dtype)
        std = torch.sqrt(self.variance.clamp_min(0.0) + self.eps).to(
            device=value.device, dtype=value.dtype
        )
        return (value - mean) / std

    def denormalize(self, value: torch.Tensor) -> torch.Tensor:
        self._validate_value(value)
        mean = self.mean.to(device=value.device, dtype=value.dtype)
        std = torch.sqrt(self.variance.clamp_min(0.0) + self.eps).to(
            device=value.device, dtype=value.dtype
        )
        return value * std + mean

    def _validate_value(self, value: torch.Tensor) -> None:
        if value.shape[-1] != self.dim:
            raise ValueError(
                f"Expected world-latent dim {self.dim}, got {value.shape[-1]}"
            )


class WorldLatentNormalizer(nn.Module):
    """Fixed per-dimension affine normalization for Q-Former world latents."""

    def __init__(
        self,
        dim: int,
        mean: torch.Tensor | np.ndarray | float = 0.0,
        std: torch.Tensor | np.ndarray | float = 1.0,
        *,
        enabled: bool = False,
        eps: float = 1.0e-6,
    ):
        super().__init__()
        self.dim = int(dim)
        self.enabled = bool(enabled)
        self.eps = float(eps)
        if self.dim <= 0:
            raise ValueError(f"World-latent dim must be positive, got {self.dim}")
        mean_t = torch.as_tensor(mean, dtype=torch.float32).reshape(-1)
        std_t = torch.as_tensor(std, dtype=torch.float32).reshape(-1)
        if mean_t.numel() == 1:
            mean_t = mean_t.expand(self.dim).clone()
        if std_t.numel() == 1:
            std_t = std_t.expand(self.dim).clone()
        if mean_t.numel() != self.dim or std_t.numel() != self.dim:
            raise ValueError(
                f"World-latent stats must have {self.dim} values, got "
                f"mean={mean_t.numel()} std={std_t.numel()}"
            )
        if not torch.isfinite(mean_t).all() or not torch.isfinite(std_t).all():
            raise ValueError("World-latent stats must be finite")
        if (std_t <= 0).any():
            raise ValueError("World-latent std must be strictly positive")
        self.register_buffer("mean", mean_t.contiguous())
        self.register_buffer("std", std_t.clamp_min(self.eps).contiguous())

    @classmethod
    def from_npz(
        cls,
        path: str | Path,
        *,
        dim: int,
        eps: float = 1.0e-6,
    ) -> "WorldLatentNormalizer":
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing world-latent stats: {path}. Run "
                "scripts/compute_world_latent_stats.py before normalized Stage2 training."
            )
        with np.load(path, allow_pickle=False) as payload:
            if "mean" not in payload or "std" not in payload:
                raise ValueError(f"World-latent stats must contain mean/std: {path}")
            stored_version = (
                str(payload["format_version"].item())
                if "format_version" in payload
                else None
            )
            if stored_version != WORLD_LATENT_NORMALIZATION_VERSION:
                raise ValueError(
                    "World-latent stats format mismatch: "
                    f"file={stored_version!r}, expected={WORLD_LATENT_NORMALIZATION_VERSION!r}"
                )
            stored_dim = (
                int(payload["world_latent_dim"].item())
                if "world_latent_dim" in payload
                else int(np.asarray(payload["mean"]).size)
            )
            if stored_dim != int(dim):
                raise ValueError(
                    f"World-latent stats dim mismatch: file={stored_dim}, model={dim}"
                )
            return cls(
                dim=int(dim),
                mean=payload["mean"],
                std=payload["std"],
                enabled=True,
                eps=eps,
            )

    def normalize(self, value: torch.Tensor) -> torch.Tensor:
        self._validate_value(value)
        if not self.enabled:
            return value
        mean = self.mean.to(device=value.device, dtype=value.dtype)
        std = self.std.to(device=value.device, dtype=value.dtype)
        return (value - mean) / std

    def denormalize(self, value: torch.Tensor) -> torch.Tensor:
        self._validate_value(value)
        if not self.enabled:
            return value
        mean = self.mean.to(device=value.device, dtype=value.dtype)
        std = self.std.to(device=value.device, dtype=value.dtype)
        return value * std + mean

    def _validate_value(self, value: torch.Tensor) -> None:
        if value.shape[-1] != self.dim:
            raise ValueError(
                f"Expected world-latent dim {self.dim}, got {value.shape[-1]}"
            )
