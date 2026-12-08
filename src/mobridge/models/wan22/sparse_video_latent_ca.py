"""Gated video-to-latent cross-attention for sparse post-MoT-layer insertion."""
from __future__ import annotations

import torch
from torch import nn

from .wan_video_dit import RMSNorm, flash_attention, rope_apply
from ..physical_time import rope_sequence_length, slice_rope


class VideoLatentCrossAttention(nn.Module):
    """Read latent hidden states without changing video at initialization.

    The caller owns visibility: the separate allow-mask must exclude the clean
    first-frame video rows and any dropped latent groups/packages. All-masked
    rows contribute exactly zero, including the output projection's bias.
    """

    def __init__(self, video_dim: int, latent_dim: int, num_heads: int,
                 attn_head_dim: int, eps: float = 1e-6):
        super().__init__()
        self.num_heads = int(num_heads)
        attention_dim = self.num_heads * int(attn_head_dim)
        self.video_norm = nn.LayerNorm(video_dim, eps=eps)
        self.latent_norm = nn.LayerNorm(latent_dim, eps=eps)
        self.q = nn.Linear(video_dim, attention_dim)
        self.k = nn.Linear(latent_dim, attention_dim)
        self.v = nn.Linear(latent_dim, attention_dim)
        self.o = nn.Linear(attention_dim, video_dim)
        self.norm_q = RMSNorm(attention_dim, eps=eps)
        self.norm_k = RMSNorm(attention_dim, eps=eps)
        # Projections retain their normal initialization. A zero gate keeps
        # the inherited network exact while allowing the gate to learn first.
        self.gate = nn.Parameter(torch.zeros(()))

    @staticmethod
    def validate_mask(mask: torch.Tensor, video: torch.Tensor,
                      latent: torch.Tensor) -> None:
        if video.ndim != 3 or latent.ndim != 3 or video.shape[0] != latent.shape[0]:
            raise ValueError("Video/latent hidden states must be [B,S,D] with the same batch")
        if not video.shape[1] or not latent.shape[1]:
            raise ValueError("Video/latent cross-attention requires nonempty token sequences")
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
            raise ValueError("video_latent_attention_mask must be a boolean tensor")
        pair_shape = (video.shape[1], latent.shape[1])
        if tuple(mask.shape) not in (pair_shape, (video.shape[0], *pair_shape)):
            raise ValueError(
                "video_latent_attention_mask must be [videoS,latentS] or [B,videoS,latentS]; "
                f"got {tuple(mask.shape)} for batch={video.shape[0]}, lengths={pair_shape}"
            )

    def forward(self, video: torch.Tensor, latent: torch.Tensor,
                video_freqs: torch.Tensor, latent_freqs: torch.Tensor,
                attention_mask: torch.Tensor, *, query_start: int = 0) -> torch.Tensor:
        self.validate_mask(attention_mask, video, latent)
        key, value = self.project_latent(latent, latent_freqs)
        return self.forward_with_kv(video, video_freqs, key, value, attention_mask,
                                    query_start=query_start)

    def project_latent(self, latent: torch.Tensor,
                       latent_freqs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Cache this CA's own post-block latent K/V, without detaching gradients.

        These projections are not interchangeable with the MoT self-attention
        cache: the latter is made from block *inputs* with different weights.
        """
        if latent.ndim != 3 or not latent.shape[1]:
            raise ValueError("Cached video/latent CA requires nonempty [B,S,D] latents")
        latent_input = self.latent_norm(latent)
        key = rope_apply(self.norm_k(self.k(latent_input)), latent_freqs, self.num_heads)
        return key, self.v(latent_input)

    def forward_with_kv(self, video: torch.Tensor, video_freqs: torch.Tensor,
                        key: torch.Tensor, value: torch.Tensor,
                        attention_mask: torch.Tensor, *, query_start: int = 0) -> torch.Tensor:
        """Read projected latent K/V with the same visibility/bias semantics.

        A nonzero ``query_start`` is a structural promise from the caller that
        every preceding row is invisible in ``attention_mask``. Native I2V uses
        this for R + G0, without inspecting device mask values or synchronizing
        the host. It skips only query-side work; latent K/V remain unchanged.
        """
        self.validate_mask(attention_mask, video, key)
        if key.shape != value.shape or key.shape[-1] != self.q.out_features:
            raise ValueError("Cached video/latent CA key/value shapes do not match")
        if (isinstance(query_start, bool) or not isinstance(query_start, int)
                or not 0 <= query_start <= video.shape[1]):
            raise ValueError("query_start must be an integer within the video sequence")
        # Action-only I2V may have R + G0 and no future video queries. Retain
        # the old all-masked path there, including zero (not absent) gradients
        # for CA parameters, rather than creating a new empty-attention path.
        if query_start == video.shape[1]:
            query_start = 0
        if query_start and rope_sequence_length(video_freqs) != video.shape[1]:
            raise ValueError("Query pruning requires full video RoPE positions")
        allow = attention_mask.to(device=video.device)
        if allow.ndim == 2:
            allow = allow.unsqueeze(0).expand(video.shape[0], -1, -1)
        query_video = video[:, query_start:]
        if query_start:
            allow = allow[:, query_start:]
            video_freqs = slice_rope(video_freqs, query_start)
        has_keys = allow.any(dim=-1)
        # Give otherwise-empty rows a finite attention calculation, then mask
        # their residual after the output bias. No backend-specific all-masked
        # softmax behavior or latent leakage is relied upon.
        first_key = torch.arange(key.shape[1], device=video.device) == 0
        safe_allow = allow | (~has_keys[..., None] & first_key)

        video_input = self.video_norm(query_video)
        q = rope_apply(self.norm_q(self.q(video_input)), video_freqs, self.num_heads)
        attended = flash_attention(q, key, value, self.num_heads, ctx_mask=safe_allow[:, None])
        residual = self.o(attended).masked_fill(~has_keys[..., None], 0)
        # Do not special-case gate==0: its gradient is needed during training.
        updated = query_video + self.gate * residual
        return torch.cat((video[:, :query_start], updated), dim=1) if query_start else updated
