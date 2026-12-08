from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


class ChannelFeatureStandardizer(nn.Module):
    """Optional channel-wise ``(x - mean) / std`` for frozen VFM outputs.

    Statistics may be channel-only ``[C]`` or spatial ``[C, ...]``. Spatial
    mean/variance are reduced with the total-variance identity used by FastWAM,
    which makes the resulting channel statistics independent of token count.
    """

    def __init__(
        self,
        *,
        enabled: bool = False,
        stats_path: str | Path | None = None,
        eps: float = 1.0e-6,
    ):
        super().__init__()
        self.enabled = bool(enabled)
        self.stats_path = None if stats_path in (None, "") else str(stats_path)
        self.eps = float(eps)
        self.register_buffer("mean", torch.empty(0), persistent=False)
        self.register_buffer("std", torch.empty(0), persistent=False)
        if self.enabled:
            if self.stats_path is None:
                raise ValueError("normalize_features=true requires stats_path")
            self._load_stats(Path(self.stats_path))

    def _load_stats(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"VFM feature stats file not found: {path}")
        stats = torch.load(path, map_location="cpu", weights_only=True)
        mean = stats.get("patch_mean", stats.get("mean"))
        std = stats.get("patch_std", stats.get("std"))
        var = stats.get("var")
        if mean is None or (std is None and var is None):
            raise ValueError(f"VFM stats must contain mean and std/var: keys={list(stats.keys())}")
        mean = mean.float()
        if std is None:
            var = var.float()
            if mean.shape != var.shape:
                raise ValueError(f"VFM stats mean/var shape mismatch: {tuple(mean.shape)} vs {tuple(var.shape)}")
            if mean.ndim > 1:
                reduce_dims = tuple(range(1, mean.ndim))
                channel_mean = mean.mean(dim=reduce_dims)
                channel_var = (var + mean.square()).mean(dim=reduce_dims) - channel_mean.square()
                mean = channel_mean
                std = channel_var.clamp_min(0).sqrt()
            else:
                std = var.clamp_min(0).sqrt()
        else:
            std = std.float()
            if mean.ndim > 1 or std.ndim > 1:
                raise ValueError(
                    "Spatial VFM stats must provide var so channel variance can be reduced correctly, "
                    f"got mean={tuple(mean.shape)}, std={tuple(std.shape)}"
                )
        if mean.ndim != 1 or std.ndim != 1 or mean.shape != std.shape:
            raise ValueError(f"VFM channel stats must be matching [C], got {tuple(mean.shape)} and {tuple(std.shape)}")
        self.mean = mean.contiguous()
        self.std = std.clamp_min(self.eps).contiguous()

    def forward(self, features: torch.Tensor, *, channel_dim: int = 1) -> torch.Tensor:
        if not self.enabled:
            return features
        channel_dim = int(channel_dim) % features.ndim
        if int(features.shape[channel_dim]) != int(self.mean.numel()):
            raise ValueError(
                f"VFM feature channel mismatch: features={features.shape[channel_dim]} stats={self.mean.numel()}"
            )
        shape = [1] * features.ndim
        shape[channel_dim] = int(self.mean.numel())
        mean = self.mean.to(device=features.device, dtype=features.dtype).view(shape)
        std = self.std.to(device=features.device, dtype=features.dtype).view(shape)
        return (features - mean) / std
