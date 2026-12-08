from __future__ import annotations

import torch


def _expand_empty_context(
    empty_context: torch.Tensor,
    empty_context_mask: torch.Tensor,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if empty_context.ndim == 2:
        empty_context = empty_context.unsqueeze(0)
    if empty_context_mask.ndim == 1:
        empty_context_mask = empty_context_mask.unsqueeze(0)
    if empty_context.ndim != 3 or empty_context_mask.ndim != 2:
        raise ValueError(
            "`empty_context/empty_context_mask` must be [L,D]/[L] or [1,L,D]/[1,L], "
            f"got {tuple(empty_context.shape)} and {tuple(empty_context_mask.shape)}"
        )
    if empty_context.shape[0] not in (1, batch_size):
        raise ValueError(f"empty context batch must be 1 or {batch_size}, got {empty_context.shape[0]}")
    if empty_context.shape[0] == 1 and batch_size > 1:
        empty_context = empty_context.expand(batch_size, -1, -1)
        empty_context_mask = empty_context_mask.expand(batch_size, -1)
    return empty_context, empty_context_mask


def apply_context_dropout(
    context: torch.Tensor,
    context_mask: torch.Tensor,
    empty_context: torch.Tensor,
    empty_context_mask: torch.Tensor,
    p_empty: float,
    training: bool,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Replace full text contexts with the cached empty prompt embedding per sample."""

    if context.ndim != 3 or context_mask.ndim != 2:
        raise ValueError(f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}")
    if context.shape[:2] != context_mask.shape:
        raise ValueError(f"context/mask shape mismatch: {tuple(context.shape)} vs {tuple(context_mask.shape)}")
    if not 0.0 <= float(p_empty) <= 1.0:
        raise ValueError(f"`p_empty` must be in [0,1], got {p_empty}")

    batch_size = context.shape[0]
    empty_context, empty_context_mask = _expand_empty_context(empty_context, empty_context_mask, batch_size)
    empty_context = empty_context.to(device=context.device, dtype=context.dtype)
    empty_context_mask = empty_context_mask.to(device=context_mask.device, dtype=context_mask.dtype)

    if p_empty == 0.0:
        dropped = torch.zeros(batch_size, device=context.device, dtype=torch.bool)
        return context, context_mask, dropped
    if p_empty == 1.0:
        dropped = torch.ones(batch_size, device=context.device, dtype=torch.bool)
    elif not training:
        dropped = torch.zeros(batch_size, device=context.device, dtype=torch.bool)
        return context, context_mask, dropped
    else:
        dropped = torch.rand(batch_size, device=context.device, generator=generator) < float(p_empty)

    view_context = dropped.view(batch_size, 1, 1)
    view_mask = dropped.view(batch_size, 1)
    out_context = torch.where(view_context, empty_context, context)
    out_mask = torch.where(view_mask, empty_context_mask, context_mask)
    return out_context, out_mask, dropped


def append_context_token(
    context: torch.Tensor,
    context_mask: torch.Tensor,
    token: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if token.ndim == 2:
        token = token.unsqueeze(1)
    if token.ndim != 3 or token.shape[0] != context.shape[0] or token.shape[2] != context.shape[2]:
        raise ValueError(f"`token` must be [B,D] or [B,1,D], got {tuple(token.shape)}")
    token_mask = torch.ones((context.shape[0], token.shape[1]), device=context_mask.device, dtype=context_mask.dtype)
    return torch.cat([context, token.to(device=context.device, dtype=context.dtype)], dim=1), torch.cat(
        [context_mask, token_mask], dim=1
    )
