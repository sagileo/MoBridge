from __future__ import annotations

import torch
from torch import nn


def _spatial_patchify(x: torch.Tensor, patch: int) -> torch.Tensor:
    """Space-to-depth on the [H, W] axes of a 5D tensor.

    [B, C, T, H, W] -> [B, C * patch * patch, T, H // patch, W // patch]
    """

    if patch <= 1:
        return x
    if x.ndim != 5:
        raise ValueError(f"spatial patchify expects [B,C,T,H,W], got {tuple(x.shape)}")
    b, c, t, h, w = x.shape
    if h % patch != 0 or w % patch != 0:
        raise ValueError(f"H={h}, W={w} not divisible by patch={patch}")
    x = x.view(b, c, t, h // patch, patch, w // patch, patch)
    x = x.permute(0, 1, 4, 6, 2, 3, 5).contiguous()
    return x.view(b, c * patch * patch, t, h // patch, w // patch)


def _flatten_features(x: torch.Tensor, name: str) -> torch.Tensor:
    if x.ndim == 3:
        return x
    if x.ndim == 4:
        return x.reshape(x.shape[0], -1, x.shape[-1])
    if x.ndim == 5:
        return x.permute(0, 2, 3, 4, 1).reshape(x.shape[0], -1, x.shape[1])
    raise ValueError(f"{name} must be [B,N,D], [B,T,N,D], or [B,C,T,H,W], got {tuple(x.shape)}")


class QFormerCompressor(nn.Module):
    """WoG-style Q-Former over an ordered set of projected VFM memories."""

    def __init__(
        self,
        rae_dim: int | None,
        wan_dim: int | None,
        hidden_dim: int = 1024,
        output_dim: int = 32,
        num_layers: int = 6,
        nheads: int = 8,
        dim_feedforward: int = 2048,
        max_num_queries: int = 64,
        video_sample_stride: int = 4,
        vae_temporal_downsample_factor: int = 4,
        vae_patch_size: int = 2,
        primary_vision_name: str = "vision",
        extra_vision_dims: dict[str, int] | None = None,
        feature_order: list[str] | None = None,
    ):
        super().__init__()
        self.output_dim = int(output_dim)
        self.max_num_queries = int(max_num_queries)
        self.video_sample_stride = int(video_sample_stride)
        self.vae_temporal_downsample_factor = int(vae_temporal_downsample_factor)
        self.vae_patch_size = int(vae_patch_size)

        import os

        os.environ.setdefault("USE_TF", "0")
        os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
        from transformers import BertConfig, BertModel

        self.primary_vision_name = str(primary_vision_name)
        extra_vision_dims = dict(extra_vision_dims or {})
        self.rae_proj = (
            None
            if rae_dim is None
            else nn.Linear(int(rae_dim), int(hidden_dim))
        )
        self.wan_proj = (
            None
            if wan_dim is None
            else nn.Linear(
                int(wan_dim) * (self.vae_patch_size ** 2), int(hidden_dim)
            )
        )
        self.extra_vision_projs = nn.ModuleDict(
            {
                str(name): nn.Linear(int(dim), int(hidden_dim))
                for name, dim in extra_vision_dims.items()
            }
        )
        available = []
        if self.rae_proj is not None:
            available.append(self.primary_vision_name)
        available.extend(self.extra_vision_projs.keys())
        if self.wan_proj is not None:
            available.append("wan2_2_vae")
        self.feature_order = list(feature_order or available)
        if not self.feature_order:
            raise ValueError("Q-Former requires at least one enabled VFM feature source")
        if len(set(self.feature_order)) != len(self.feature_order):
            raise ValueError(f"duplicate Q-Former feature sources: {self.feature_order}")
        if set(self.feature_order) != set(available):
            raise ValueError(
                "Q-Former feature_order must contain every configured source exactly "
                f"once: order={self.feature_order}, configured={available}"
            )
        self.query_tokens = nn.Parameter(torch.randn(1, self.max_num_queries, int(hidden_dim)))

        qformer_config = BertConfig(
            hidden_size=int(hidden_dim),
            num_attention_heads=int(nheads),
            intermediate_size=int(dim_feedforward),
            num_hidden_layers=int(num_layers),
            add_cross_attention=True,
            is_decoder=True,
        )
        self.bert = BertModel(config=qformer_config)
        self.output_proj = nn.Linear(int(hidden_dim), self.output_dim)

    def forward(
        self,
        rae_features: torch.Tensor | None,
        wan_vae_features: torch.Tensor | None,
        action_token_count: int,
        video_transition_count: int,
        feature_sources: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        t_z = int(action_token_count)
        expected = (
            int(video_transition_count)
            * self.video_sample_stride
            * self.vae_temporal_downsample_factor
        )
        if t_z != expected:
            raise ValueError(
                "World latent token count mismatch: "
                f"T_z/action_token_count={t_z}, expected "
                f"T_video_transition={video_transition_count} * "
                f"video_sample_stride={self.video_sample_stride} * "
                f"vae_temporal_downsample_factor={self.vae_temporal_downsample_factor} = {expected}."
            )
        if t_z > self.max_num_queries:
            raise ValueError(f"T_z={t_z} exceeds max_num_queries={self.max_num_queries}")

        if feature_sources is None:
            feature_sources = {}
            if rae_features is not None:
                feature_sources[self.primary_vision_name] = rae_features
            if wan_vae_features is not None:
                feature_sources["wan2_2_vae"] = wan_vae_features
        else:
            feature_sources = dict(feature_sources)
            if rae_features is not None or wan_vae_features is not None:
                raise ValueError(
                    "Pass either feature_sources or legacy rae/wan features, not both"
                )
        if set(feature_sources) != set(self.feature_order):
            raise ValueError(
                "Q-Former feature sources do not match its configured inputs: "
                f"received={list(feature_sources)}, expected={self.feature_order}"
            )

        memory = self.project_feature_sources(feature_sources)
        queries, query_kwargs = self._query_inputs(memory, t_z)
        queries = self.bert(
            inputs_embeds=queries,
            encoder_hidden_states=memory,
            return_dict=True,
            **query_kwargs,
        ).last_hidden_state
        return self.output_proj(queries)

    def project_feature_sources(self, feature_sources: dict[str, torch.Tensor]) -> torch.Tensor:
        """Project raw memories, retaining the historical parameter names/layout."""
        if set(feature_sources) != set(self.feature_order):
            raise ValueError("Q-Former feature sources do not match configured inputs")
        projected = []
        batch_size = None
        for name in self.feature_order:
            features = feature_sources[name]
            if name == "wan2_2_vae":
                if features.ndim == 5 and self.vae_patch_size > 1:
                    features = _spatial_patchify(features, self.vae_patch_size)
                projection = self.wan_proj
            elif name == self.primary_vision_name:
                projection = self.rae_proj
            else:
                projection = self.extra_vision_projs[name]
            if projection is None:
                raise RuntimeError(f"Missing Q-Former projection for VFM source {name!r}")
            # Frozen feature extractors own their placement independently from
            # the trainable Q-Former. Treat each projection weight as the input
            # contract in both distributed and standalone runtimes.
            encoded = _flatten_features(features, f"{name}_features").to(
                device=projection.weight.device,
                dtype=projection.weight.dtype,
            )
            encoded = projection(encoded)
            current_batch = int(encoded.shape[0])
            if batch_size is None:
                batch_size = current_batch
            elif current_batch != batch_size:
                raise ValueError(
                    f"VFM batch mismatch for {name}: {current_batch} vs {batch_size}"
                )
            projected.append(encoded)
        return torch.cat(projected, dim=1)

    def _query_inputs(self, memory: torch.Tensor, action_token_count: int):
        """Query-side extension point; the original compressor is unchanged."""
        return self.query_tokens[:, :action_token_count].expand(memory.shape[0], -1, -1), {}
