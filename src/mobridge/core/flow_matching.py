from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class FlowMatchingPair:
    noisy: torch.Tensor
    timestep: torch.Tensor
    target_velocity: torch.Tensor
    noise: torch.Tensor


def _broadcast_timestep(timestep: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    if timestep.ndim != 1:
        raise ValueError(f"`timestep` must be [B], got {tuple(timestep.shape)}")
    if timestep.shape[0] != x.shape[0]:
        raise ValueError(f"`timestep` batch mismatch: {timestep.shape[0]} vs {x.shape[0]}")
    return timestep.view((x.shape[0],) + (1,) * (x.ndim - 1))


def sample_flow_matching_pair(x0: torch.Tensor, generator: torch.Generator | None = None) -> FlowMatchingPair:
    """Default rectified-flow pair: x_tau=(1-tau)*eps+tau*x0, target=x0-eps."""

    noise = torch.randn(x0.shape, device=x0.device, dtype=x0.dtype, generator=generator)
    timestep = torch.rand(x0.shape[0], device=x0.device, dtype=x0.dtype, generator=generator)
    tau = _broadcast_timestep(timestep, x0)
    noisy = (1.0 - tau) * noise + tau * x0
    target_velocity = x0 - noise
    return FlowMatchingPair(noisy=noisy, timestep=timestep, target_velocity=target_velocity, noise=noise)


def _wan_shift(u: torch.Tensor, shift: float) -> torch.Tensor:
    return float(shift) * u / (1.0 + (float(shift) - 1.0) * u)


def sample_wan_flow_matching_pair(
    x0: torch.Tensor,
    *,
    shift: float = 5.0,
    num_train_timesteps: int = 1000,
    generator: torch.Generator | None = None,
    timestep: torch.Tensor | None = None,
    noise: torch.Tensor | None = None,
) -> FlowMatchingPair:
    """FastWAM/Wan continuous-flow pair: x_sigma=(1-sigma)*x0+sigma*eps, target=eps-x0."""

    if int(num_train_timesteps) <= 0:
        raise ValueError(f"num_train_timesteps must be positive, got {num_train_timesteps}")
    if float(shift) <= 0:
        raise ValueError(f"shift must be positive, got {shift}")
    if noise is None:
        noise = torch.randn(x0.shape, device=x0.device, dtype=x0.dtype, generator=generator)
    elif noise.shape != x0.shape:
        raise ValueError(f"`noise` must match x0 shape {tuple(x0.shape)}, got {tuple(noise.shape)}")
    else:
        noise = noise.to(device=x0.device, dtype=x0.dtype)
    if timestep is None:
        u = torch.rand(x0.shape[0], device=x0.device, dtype=torch.float32, generator=generator)
        sigma = _wan_shift(u, shift).to(dtype=x0.dtype)
        timestep = sigma * float(num_train_timesteps)
    else:
        if timestep.ndim != 1 or timestep.shape[0] != x0.shape[0]:
            raise ValueError(
                f"`timestep` must be [{x0.shape[0]}], got {tuple(timestep.shape)}"
            )
        timestep = timestep.to(device=x0.device, dtype=x0.dtype)
        sigma = timestep / float(num_train_timesteps)
        if bool(((sigma < 0) | (sigma > 1)).any().item()):
            raise ValueError("`timestep` must lie in [0, num_train_timesteps]")
    noisy = (1.0 - _broadcast_timestep(sigma, x0)) * x0 + _broadcast_timestep(sigma, x0) * noise
    target_velocity = noise - x0
    return FlowMatchingPair(noisy=noisy, timestep=timestep, target_velocity=target_velocity, noise=noise)


def wan_training_weight(
    timestep: torch.Tensor,
    *,
    shift: float = 5.0,
    num_train_timesteps: int = 1000,
    eps: float = 1e-10,
) -> torch.Tensor:
    """Training weight used by FastWAM's WanContinuousFlowMatchScheduler."""

    steps = int(num_train_timesteps)
    if steps <= 0:
        raise ValueError(f"num_train_timesteps must be positive, got {num_train_timesteps}")
    u_grid = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64, device=timestep.device)[:-1]
    t_grid = _wan_shift(u_grid, shift) * float(steps)
    y_grid = torch.exp(-2.0 * ((t_grid - (steps / 2.0)) / steps) ** 2)
    y_min = y_grid.min().to(dtype=torch.float32)
    norm_const = (y_grid - y_min).mean().to(dtype=torch.float32)

    t = timestep.to(dtype=torch.float32)
    y = torch.exp(-2.0 * ((t - (steps / 2.0)) / steps) ** 2)
    return ((y - y_min) / (norm_const + float(eps))).to(device=timestep.device)


def mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(pred.float(), target.float())


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """MSE over non-feature dimensions with per-sample bool mask [B]."""

    if mask is None:
        return mse_loss(pred, target)
    if mask.ndim != 1 or mask.shape[0] != pred.shape[0]:
        raise ValueError(f"`mask` must be [B], got {tuple(mask.shape)} for pred {tuple(pred.shape)}")
    per_sample = F.mse_loss(pred.float(), target.float(), reduction="none").flatten(1).mean(dim=1)
    weights = mask.to(device=per_sample.device, dtype=per_sample.dtype)
    denom = weights.sum().clamp_min(1.0)
    return (per_sample * weights).sum() / denom


def masked_action_flow_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    weight: torch.Tensor,
    confidence: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-sample valid-element mean MSE, then mean over the batch."""
    valid = valid.to(device=pred.device, dtype=torch.bool)
    delta = (pred.float() - target.float()).masked_fill(~valid, 0)
    squared_error = delta.square()
    if confidence is not None:
        if (not isinstance(confidence, torch.Tensor) or not confidence.is_floating_point()
                or confidence.shape != pred.shape):
            raise ValueError("Action confidence must be a floating-point tensor with the prediction shape")
        confidence = confidence.to(device=pred.device, dtype=torch.float32).masked_fill(~valid, 0)
        squared_error = squared_error * confidence
    per_sample = squared_error.sum((1, 2)) / valid.sum((1, 2)).clamp_min(1)
    return (per_sample * weight.reshape(-1)).mean()
