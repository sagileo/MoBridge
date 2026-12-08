"""Opt-in camera/body/residual Stage I with the original three MoT experts.

The data adapter owns physical-coordinate conversion and normalization.  This
model consumes 20-D normalized actions/proprio and 9-D normalized camera poses.
Groups are routing boundaries, not additional experts or an independence claim.
Teacher extraction retains Stage1Model's temporal sampling: the Wan VAE sees
the full configured RGB clip, while vision VFMs see VAE-aligned sampled frames.
Optional numerical feature masks do not alter RGB or this temporal protocol.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import logging
from pathlib import Path

import torch
from torch import nn

from mobridge.core.flow_matching import masked_action_flow_loss, sample_wan_flow_matching_pair
from mobridge.core.confidence import confidence_loss_weights
from mobridge.core.text_dropout import apply_context_dropout, append_context_token
from mobridge.models.compressor.qformer_compressor import QFormerCompressor
from mobridge.models.physical_time import (
    concat_rope, model_time_config, model_time_kwargs, physical_time_config,
    sequence_rope, time_positions, video_frame_rates,
)
from mobridge.models.video_augmentation import validate_stage1_video_augmentation
from mobridge.models.reference_text import context_payload
from mobridge.models.long_sequence import highres_dualview, inference_decoder_obs, mot_mask_kwargs
from mobridge.models.wan22.wan_video_dit import sinusoidal_embedding_1d
from mobridge.models.world_latent_mot import Stage1Model, _build_fastwam_dit_mot, _build_vfms


LATENT_NAMES = ("motion", "camera", "sink")


def latent_slices(horizon: int, sink_tokens: int) -> dict[str, slice]:
    if horizon <= 0 or sink_tokens < 0 or sink_tokens > horizon:
        raise ValueError("Require 0 <= sink_tokens <= action horizon")
    groups = {"motion": slice(0, horizon), "camera": slice(horizon, 2 * horizon)}
    if sink_tokens:
        groups["sink"] = slice(2 * horizon, 2 * horizon + sink_tokens)
    return groups


def group_query_mask(horizon: int, sink_tokens: int, *, device=None) -> torch.Tensor:
    """Bidirectional within each teacher group; no query-to-query group bridge."""
    groups = latent_slices(horizon, sink_tokens)
    mask = torch.zeros(2 * horizon + sink_tokens, 2 * horizon + sink_tokens,
                       dtype=torch.bool, device=device)
    for section in groups.values():
        mask[section, section] = True
    return mask


class GroupedQFormerCompressor(QFormerCompressor):
    def __init__(self, *args, action_horizon: int = 32, sink_tokens: int = 2, **kwargs):
        self.action_horizon = int(action_horizon)
        self.sink_tokens = int(sink_tokens)
        latent_slices(self.action_horizon, self.sink_tokens)
        kwargs["max_num_queries"] = 2 * self.action_horizon + self.sink_tokens
        super().__init__(*args, **kwargs)

    def _query_inputs(self, memory, action_token_count):
        if action_token_count != self.action_horizon:
            raise ValueError("Grouped Q-Former requires the configured action horizon")
        h, s = self.action_horizon, self.sink_tokens
        batch_size = memory.shape[0]
        # Sink slots anchor coarse windows at their endpoints: 16 and 32 in
        # the production recipe. BERT position IDs are zero based.
        sink_positions = (torch.arange(1, s + 1, device=memory.device) * h // s - 1
                          if s else torch.empty(0, device=memory.device, dtype=torch.long))
        positions = torch.cat([torch.arange(h, device=memory.device)] * 2 + [sink_positions])
        return self.query_tokens.expand(batch_size, -1, -1), {
            "attention_mask": group_query_mask(h, s, device=memory.device)
                .unsqueeze(0).expand(batch_size, -1, -1),
            "position_ids": positions.unsqueeze(0).expand(batch_size, -1),
            "use_cache": False,
        }

    def _query_group(self, memory, section):
        queries, kwargs = self._query_inputs(memory, self.action_horizon)
        kwargs["position_ids"] = kwargs["position_ids"][:, section]
        kwargs["attention_mask"] = kwargs["attention_mask"][:, section, section]
        hidden = self.bert(inputs_embeds=queries[:, section], encoder_hidden_states=memory,
                           return_dict=True, **kwargs).last_hidden_state
        return self.output_proj(hidden)

    def motion_from_features(self, features):
        return self._query_group(self.project_feature_sources(features), slice(0, self.action_horizon))

    def _project_feature_source_pair(self, features, motion_features, motion_masks=None):
        """Project both memories together, reusing whole-token zero masking.

        ``motion_masks`` describes numerical zeroing on the *native* VFM grid.
        Wan spatial patchification can mix kept and erased subcells into one
        input vector, so that projection must still see the exact masked vector.
        No parameters or projected memories are cached across forward calls.
        """
        from .compressor.qformer_compressor import _flatten_features, _spatial_patchify

        expected = set(self.feature_order)
        if set(features) != expected or set(motion_features) != expected:
            raise ValueError("Q-Former feature sources do not match configured inputs")
        if motion_masks is not None and set(motion_masks) != expected:
            raise ValueError("Motion token masks must cover every Q-Former feature source")
        full_parts, motion_parts = [], []
        batch_size = None
        for name in self.feature_order:
            raw, masked_raw = features[name], motion_features[name]
            if raw.shape != masked_raw.shape:
                raise ValueError(f"Motion/full feature shape mismatch for {name}")
            if name == "wan2_2_vae":
                projection = self.wan_proj
                patchify = raw.ndim == 5 and self.vae_patch_size > 1
            else:
                projection = (self.rae_proj if name == self.primary_vision_name
                              else self.extra_vision_projs[name])
                patchify = False
            if projection is None:
                raise RuntimeError(f"Missing Q-Former projection for {name}")

            def flatten(value):
                if patchify:
                    value = _spatial_patchify(value, self.vae_patch_size)
                return _flatten_features(value, f"{name}_features").to(
                    device=projection.weight.device, dtype=projection.weight.dtype)

            value = flatten(raw)
            if batch_size is None:
                batch_size = value.shape[0]
            elif batch_size != value.shape[0]:
                raise ValueError("VFM batch mismatch in paired Q-Former memories")
            if raw is masked_raw and motion_masks is None:
                full = motion = projection(value)
            elif motion_masks is not None and not patchify:
                # W @ 0 + bias: preserve the bias exactly, rather than masking
                # the projected vector (which would incorrectly erase bias).
                drop = motion_masks[name].to(device=value.device, dtype=torch.bool)
                if (drop.ndim < 2 or drop.shape[0] != value.shape[0]
                        or drop.numel() != value.shape[0] * value.shape[1]):
                    raise ValueError(f"Motion token mask shape mismatch for {name}")
                full = projection(value)
                bias = (projection.bias.to(dtype=full.dtype) if projection.bias is not None
                        else full.new_zeros(()))
                motion = torch.where(drop.reshape(*value.shape[:2], 1), bias, full)
            else:
                # Partial Wan patches and legacy callers without mask metadata
                # retain the exact old linear inputs, but issue one batched GEMM.
                both = projection(torch.cat([value, flatten(masked_raw)], dim=0))
                full, motion = both.split(batch_size, dim=0)
            full_parts.append(full)
            motion_parts.append(motion)
        return torch.cat(full_parts, dim=1), torch.cat(motion_parts, dim=1)

    def _query_memory_pair(self, full_memory, motion_memory):
        """Run isolated motion and camera(/sink) queries in one BERT batch.

        Dropout retains its distribution in training, but batching changes the
        RNG consumption order relative to the historical two-forward path.
        """
        queries, kwargs = self._query_inputs(full_memory, self.action_horizon)
        h, s = self.action_horizon, self.sink_tokens
        batch, other_length = full_memory.shape[0], h + s
        motion_queries = torch.nn.functional.pad(queries[:, :h], (0, 0, 0, s))
        motion_positions = torch.nn.functional.pad(kwargs["position_ids"][:, :h], (0, s))
        motion_attention = torch.zeros(batch, other_length, other_length,
                                       dtype=torch.bool, device=queries.device)
        motion_attention[:, :h, :h] = kwargs["attention_mask"][:, :h, :h]
        # Legacy sink-bearing models need padding to batch equal query lengths.
        # Real queries cannot read it; dummy rows retain one key to avoid NaNs.
        motion_attention[:, h:, 0] = True
        hidden = self.bert(
            inputs_embeds=torch.cat([motion_queries, queries[:, h:]], dim=0),
            encoder_hidden_states=torch.cat([motion_memory, full_memory], dim=0),
            position_ids=torch.cat([motion_positions, kwargs["position_ids"][:, h:]], dim=0),
            attention_mask=torch.cat([motion_attention, kwargs["attention_mask"][:, h:, h:]], dim=0),
            use_cache=False, return_dict=True,
        ).last_hidden_state
        motion, other = self.output_proj(hidden).split(batch, dim=0)
        return torch.cat([motion[:, :h], other], dim=1)

    def forward(self, rae_features, wan_vae_features, action_token_count,
                video_transition_count, feature_sources=None, motion_feature_sources=None,
                motion_feature_masks=None, camera_feature_sources=None):
        if camera_feature_sources is not None:
            if self.sink_tokens or motion_feature_sources is None or feature_sources is None:
                raise ValueError("Dual memories require motion/camera sources and no sink queries")
            if rae_features is not None or wan_vae_features is not None:
                raise ValueError("Dual memories require named feature sources")
            expected = video_transition_count * self.video_sample_stride * self.vae_temporal_downsample_factor
            if action_token_count != expected or action_token_count != self.action_horizon:
                raise ValueError("Dual-memory Q-Former action/video time mismatch")
            # Both exact pre-projection inputs share one batched GEMM per VFM.
            # In particular, native Wan masking precedes spatial patchification.
            camera_memory, motion_memory = self._project_feature_source_pair(
                camera_feature_sources, motion_feature_sources)
            return self._query_memory_pair(camera_memory, motion_memory)
        if motion_feature_sources is None:
            return super().forward(rae_features, wan_vae_features, action_token_count,
                                   video_transition_count, feature_sources)
        if rae_features is not None or wan_vae_features is not None or feature_sources is None:
            raise ValueError("Motion-specific memory requires named feature_sources")
        expected = video_transition_count * self.video_sample_stride * self.vae_temporal_downsample_factor
        if action_token_count != expected or action_token_count != self.action_horizon:
            raise ValueError("Motion-specific Q-Former action/video time mismatch")
        full_memory, motion_memory = self._project_feature_source_pair(
            feature_sources, motion_feature_sources, motion_feature_masks)
        return self._query_memory_pair(full_memory, motion_memory)


def build_disentangled_attention_mask(
    *, horizon: int, sink_tokens: int, video_seq_len: int,
    video_tokens_per_frame: int, latent_keep: torch.Tensor | None = None,
    device=None, drop_sink: bool = False, drop_motion: bool = False, drop_camera: bool = False,
    video_latent_self_attention: bool = True,
) -> torch.Tensor:
    """Allow-mask in fixed expert order [latent, video, action+camera]."""
    groups = latent_slices(horizon, sink_tokens)
    nz = 2 * horizon + sink_tokens
    if not 0 < video_tokens_per_frame <= video_seq_len:
        raise ValueError("The video sequence must contain a clean first-frame prefix")
    v = slice(nz, nz + video_seq_len)
    first = slice(nz, nz + video_tokens_per_frame)
    future = slice(first.stop, v.stop)
    action = slice(v.stop, v.stop + horizon)
    camera = slice(action.stop, action.stop + horizon)
    mask = torch.zeros(camera.stop, camera.stop, dtype=torch.bool, device=device)
    for section in groups.values():
        mask[section, section] = True
        mask[section, first] = True
    mask[first, first] = True
    mask[future, v] = True
    mask[future, :nz] = video_latent_self_attention
    for rows, latent in ((action, groups["motion"]), (camera, groups["camera"])):
        mask[rows, rows] = True
        mask[rows, first] = True
        mask[rows, latent] = True
    if latent_keep is not None:
        keep = torch.as_tensor(latent_keep, device=mask.device, dtype=torch.bool)
        if keep.ndim != 1:
            raise ValueError("latent_keep must be one boolean per sample")
        mask = mask.unsqueeze(0).expand(keep.shape[0], -1, -1).clone()
        # Drop the complete package, including latent-to-latent keys. Every
        # latent query still has the clean prefix, so no row is fully masked.
        mask[:, :, :nz] &= keep[:, None, None]
    if drop_sink and "sink" in groups:
        # Inference ablation: hide sink K/V from every query, including sink
        # queries. Keep their slots and clean-prefix access (no empty rows).
        mask[..., groups["sink"]] = False
    if drop_motion:
        mask[..., groups["motion"]] = False
    if drop_camera:
        mask[..., groups["camera"]] = False
    return mask


def _routed_linear(heads: nn.ModuleDict, value: torch.Tensor, sources: Sequence[str]):
    """Per-example routing with all heads in autograd on single-source ranks."""
    if value.shape[0] != len(sources) or set(sources) - set(heads):
        raise ValueError(f"Invalid source routing: {list(sources)}, available={list(heads)}")
    out = None
    for name, head in heads.items():
        projected = head(value.to(dtype=head.weight.dtype))
        active = torch.tensor([source == name for source in sources], device=value.device)
        active = active.reshape((len(sources),) + (1,) * (value.ndim - 1))
        routed = projected * active.to(projected.dtype)
        out = routed if out is None else out + routed
    return out


class DisentangledStage1Model(Stage1Model):
    """Train Q-Former and three DiTs; never train the feature extractors."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        opts = dict(getattr(self.cfg, "disentangled_stage1", None) or {})
        self.sink_tokens = int(opts.get("sink_tokens", 2))
        self.horizon = int(self.cfg.action_horizon)
        from .long_sequence import long_sequence_config
        self.long_sequence_options = long_sequence_config(self.cfg)
        self.motion_only = bool((opts.get("ucm_camera") or {}).get("enabled", False))
        if self.motion_only and (self.sink_tokens or int(opts.get("camera_tokens", 0))):
            raise ValueError("Motion-only mode requires zero camera/sink latent tokens")
        self.group_slices = ({"motion": slice(0, self.horizon)} if self.motion_only
                             else latent_slices(self.horizon, self.sink_tokens))
        if model_time_config(self) is not None:
            if (not getattr(self, "native_i2v", False) or self.sink_tokens
                    or (opts.get("short_history") or {}).get("enabled", False)):
                raise ValueError("physical_time_v1 requires sinkless native I2V without short history")
        self.latent_dropout_prob = float(opts.get("latent_dropout_prob", 0.1))
        self.lambda_camera = float(opts.get("lambda_camera", 1.0))
        self.cross_pair_options = dict(opts.get("cross_pair") or {})
        if self.cross_pair_options.get("enabled", False):
            if self.sink_tokens:
                raise ValueError("Cross-pair supervision requires the sinkless motion/camera topology")
            for key in ("action_weight", "camera_weight"):
                value = float(self.cross_pair_options.get(key, .25))
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"cross_pair.{key} must be finite and nonnegative")
        self.featuremask_options = dict(opts.get("featuremask") or {})
        self._online_featuremask_client = None
        self._featuremask_diagnostics = None
        probability = float(self.featuremask_options.get("probability", .5))
        if not 0 <= probability <= 1:
            raise ValueError("Featuremask probability must be in [0,1]")
        if self.featuremask_options.get("enabled", False):
            aug = dict(getattr(self.cfg, "stage1_video_augmentation", None) or {})
            if any(float((aug.get(view) or {}).get("crop_prob", 0)) for view in ("encoder_view", "decoder_view")):
                raise ValueError("Featuremask currently requires color-only augmentation (no crop)")
        if not 0 <= self.latent_dropout_prob <= 1:
            raise ValueError("latent_dropout_prob must be in [0,1]")
        latent_regression = bool((opts.get("latent_regression") or {}).get("enabled", False))
        if latent_regression:
            if self.action_expert is not None:
                raise ValueError("Latent regression must not construct an ActionDiT")
        else:
            if self.action_expert is None or not self.action_expert.has_routed_action_io:
                raise ValueError("Disentangled Stage I requires source-routed action I/O")
            probe = next(self.action_expert.parameters())
            if not self.motion_only:
                self.action_expert.camera_encoder = nn.Linear(9, self.action_expert.hidden_dim).to(probe)
                self.action_expert.camera_decoder = nn.Linear(self.action_expert.hidden_dim, 9).to(probe)
            self.action_expert.group_embedding = nn.Embedding(1 if self.motion_only else 2, self.action_expert.hidden_dim).to(probe)
        latent_probe = next(self.latent_expert.parameters())
        self.latent_expert.group_embedding = nn.Embedding(len(self.group_slices), self.latent_expert.hidden_dim).to(latent_probe)
        if self.action_expert is not None:
            nn.init.normal_(self.action_expert.group_embedding.weight, std=0.02)
        nn.init.normal_(self.latent_expert.group_embedding.weight, std=0.02)
        self.video_latent_ca_options = dict(opts.get("video_latent_cross_attention") or {})
        if self.video_latent_ca_options.get("enabled", False):
            if self.sink_tokens:
                raise ValueError("Sparse video-latent CA requires the sinkless motion/camera topology")
            self.mot.enable_video_latent_cross_attention(
                every_n_blocks=int(self.video_latent_ca_options.get("every_n_blocks", 4)))
        if self.featuremask_options.get("mode", "motion") == "dual":
            if self.sink_tokens or not self.featuremask_options.get("enabled", False):
                raise ValueError("Dual featuremask requires enabled masking and no sink")
            if probability != 1 or self.featuremask_options.get("online", {}).get("enabled", False):
                raise ValueError("Dual featuremask is always enabled and requires offline SAM/TCP caches")

    def train(self, mode=True):
        super().train(mode)
        # Stage1Model.configure_trainable calls train during construction.
        for name in ("raev2", "wan_vae"):
            module = getattr(self, name, None)
            if module is not None:
                module.eval()
        return self

    def _sources(self, batch, batch_size):
        value = batch.get("source", batch.get("action_space_id"))
        if isinstance(value, str):
            value = [value] * batch_size
        if not isinstance(value, (list, tuple)) or len(value) != batch_size:
            raise ValueError("source must identify every sample's action/proprio adapter")
        sources = tuple(str(item) for item in value)
        if set(sources) - set(self._source_interface_routes()):
            raise ValueError(f"Unsupported action sources: {sources}")
        return sources

    def _source_interface_routes(self):
        from .embodiment_routing import source_interface_routes
        return source_interface_routes(self.cfg)

    def _action_routes(self, sources):
        routes = self._source_interface_routes()
        return tuple(routes[source] for source in sources)

    def _batch_embodiment_ids(self, batch, batch_size):
        # Mixed-source batches need a per-row lookup. The generic legacy
        # model only infers a single ID for a homogeneous batch.
        if self.cfg.use_embodiment_context and batch.get("embodiment_id") is None:
            mapping = dict(self.cfg.embodiment_source_ids or {})
            sources = self._sources(batch, batch_size)
            if set(sources) - set(mapping):
                raise ValueError("Every source requires an explicit target embodiment ID")
            batch = dict(batch, embodiment_id=torch.tensor(
                [mapping[source] for source in sources], device=self.device, dtype=torch.long))
        return super()._batch_embodiment_ids(batch, batch_size)

    def _batch_context(self, batch, p_empty):
        # A text-free task must stay text-free during evaluation/CFG too.
        # Those callers pass zero to disable *stochastic* dropout; do not let
        # that reintroduce captions when training always used empty T5.
        if float(self.cfg.stage1_text_dropout_prob) == 1.0:
            p_empty = 1.0
        context = batch["context"].to(self.device)
        mask = batch["context_mask"].to(device=self.device, dtype=torch.bool)
        empty = batch.get("empty_context")
        empty_mask = batch.get("empty_context_mask")
        if empty is None or empty_mask is None:
            if p_empty:
                raise ValueError("Text dropout/CFG requires cached empty text context")
            empty, empty_mask = context, mask
        context, mask, dropped = apply_context_dropout(
            context, mask, empty, empty_mask, p_empty=p_empty, training=self.training)
        context, mask = self._prepend_embodiment_context(batch, context, mask)
        if self.proprio_encoder is not None and batch.get("proprio") is not None:
            proprio = batch["proprio"].to(self.device)
            valid = batch["proprio_mask"].to(device=self.device, dtype=torch.bool)
            if proprio.ndim != 3 or proprio.shape[1] != 1 or valid.shape != proprio.shape:
                raise ValueError("proprio and proprio_mask must both be [B,1,D]")
            token = self._encode_proprio(proprio.masked_fill(~valid, 0),
                                          self._sources(batch, context.shape[0]))
            context, mask = append_context_token(context, mask, token)
            mask[:, -1] &= valid.flatten(1).any(1)
        return context, mask, dropped

    def _encode_proprio(self, proprio, sources):
        return _routed_linear(self.proprio_encoder, proprio, self._action_routes(sources))

    def _encode_action(self, action, sources):
        return _routed_linear(self.action_expert.action_encoders, action, self._action_routes(sources))

    def _sanitize_action_state(self, action, sources):
        """Opt-in structural slots; legacy tasks preserve their noise path."""
        return action

    def _sample_action_flow_pair(self, actions, batch):
        return self._sample_flow_pair(actions)

    def _action_reconstruction_loss(self, pred, pair, valid, confidence, batch):
        return masked_action_flow_loss(pred, pair.target_velocity, valid,
            self._flow_weight(pair.timestep), confidence=confidence), {}

    def _sample_flow_pair(self, target):
        steps = int(self.cfg.flow_num_train_timesteps)
        ids = torch.randint(steps, (target.shape[0],), device=target.device)
        u = 1.0 - ids.float() / steps
        shift = float(self.cfg.flow_train_shift)
        sigma = shift * u / (1 + (shift - 1) * u)
        timestep = sigma * steps
        if getattr(self, "shared_tcp_mano_options", {}).get("sequence_timestep_precision") == "fp32":
            # Keep the sampled phase, not a BF16-rounded timestep. Match the
            # native-video FP32 interpolation without upcasting stored targets.
            from mobridge.core.flow_matching import FlowMatchingPair
            noise = torch.randn_like(target)
            scale = sigma.reshape(-1, *([1] * (target.ndim - 1)))
            noisy = ((1 - scale) * target.float() + scale * noise.float()).to(target.dtype)
            return FlowMatchingPair(noisy=noisy, timestep=timestep,
                target_velocity=noise - target, noise=noise)
        return sample_wan_flow_matching_pair(target, timestep=timestep.to(target.dtype),
            shift=shift, num_train_timesteps=steps)

    def _freqs(self, expert, raw_steps, sentinel, device, *, frame_times_sec=None):
        clock = model_time_config(self)
        if clock is not None:
            if frame_times_sec is None or frame_times_sec.ndim != 2:
                raise ValueError("physical_time_v1 sequence states require explicit frame_times_sec")
            indices = torch.as_tensor(raw_steps, device=device, dtype=torch.long)
            positions = time_positions(frame_times_sec.to(device), clock).index_select(1, indices)
            return sequence_rope(expert, positions, sentinel)
        positions = torch.as_tensor(raw_steps, device=device, dtype=torch.float64)
        positions = positions / (int(self.cfg.video_sample_stride) * int(self.cfg.vae_temporal_downsample_factor))
        f = positions[:, None] * expert.rope_3d_f_base.to(device)
        spatial = torch.full_like(positions, sentinel)[:, None]
        h = spatial * expert.rope_3d_h_base.to(device)
        w = spatial * expert.rope_3d_w_base.to(device)
        phase = torch.cat([f, h, w], dim=-1).float()
        return torch.polar(torch.ones_like(phase), phase).unsqueeze(1)

    def _latent_pre_state(self, world_latent, context, context_mask, latent_keep=None, *, frame_times_sec=None):
        expected = (2 * self.horizon + self.sink_tokens, int(self.cfg.world_latent_dim))
        if tuple(world_latent.shape[1:]) != expected:
            raise ValueError(f"Expected latent [B,{expected[0]},{expected[1]}], got {world_latent.shape}")
        state = self._sequence_pre_dit(self.latent_expert, world_latent,
            self._zero_timestep(world_latent), context, context_mask)
        raw_steps = torch.arange(1, self.horizon + 1, device=world_latent.device)
        freqs = [
            self._freqs(self.latent_expert, raw_steps, -2.0, world_latent.device, frame_times_sec=frame_times_sec),
            self._freqs(self.latent_expert, raw_steps, -3.0, world_latent.device, frame_times_sec=frame_times_sec),
        ]
        if self.sink_tokens:
            sink_steps = torch.arange(1, self.sink_tokens + 1, device=world_latent.device) * self.horizon / self.sink_tokens
            freqs.append(self._freqs(self.latent_expert, sink_steps, -4.0, world_latent.device))
        state["freqs"] = concat_rope(freqs)
        ids = torch.tensor([0] * self.horizon + [1] * self.horizon + [2] * self.sink_tokens,
                           device=world_latent.device)
        state["tokens"] = state["tokens"] + self.latent_expert.group_embedding(ids)[None]
        state["latent_keep"] = latent_keep
        return state

    def _action_camera_pre_state(self, action, camera, action_t, camera_t, context, context_mask, sources,
                                 *, frame_times_sec=None):
        expert = self.action_expert
        action_tokens = self._encode_action(action, sources)
        camera_tokens = expert.camera_encoder(camera.to(expert.camera_encoder.weight.dtype))
        if action.shape[1] != self.horizon or camera.shape[1:] != (self.horizon, 9):
            raise ValueError(f"Action/camera sequences must share the configured {self.horizon}-step horizon")
        action_tokens = action_tokens + expert.group_embedding.weight[0]
        camera_tokens = camera_tokens + expert.group_embedding.weight[1]

        def modulation(timestep):
            if getattr(self, "shared_tcp_mano_options", {}).get("sequence_timestep_precision") == "fp32":
                # Cast only after the sinusoid: BF16 merges 995 and 997 into
                # the same input phase, even though the MLP may stay BF16.
                features = sinusoidal_embedding_1d(expert.freq_dim, timestep.float())
                features = features.to(dtype=expert.time_embedding[0].weight.dtype)
            else:
                features = sinusoidal_embedding_1d(expert.freq_dim, timestep.to(action_tokens.dtype))
            time = expert.time_embedding(features)
            return expert.time_projection(time).unflatten(1, (6, expert.hidden_dim))

        t_mod = torch.cat([modulation(action_t)[:, None].expand(-1, self.horizon, -1, -1),
                           modulation(camera_t)[:, None].expand(-1, self.horizon, -1, -1)], dim=1)
        steps = torch.arange(1, self.horizon + 1, device=action.device)
        return {
            "tokens": torch.cat([action_tokens, camera_tokens], dim=1),
            "freqs": concat_rope([self._freqs(expert, steps, -1.0, action.device, frame_times_sec=frame_times_sec),
                                  self._freqs(expert, steps, -5.0, action.device, frame_times_sec=frame_times_sec)]),
            "t_mod": t_mod,
            "context": expert.text_embedding(context.to(action_tokens.dtype)),
            "context_mask": context_mask[:, None].expand(-1, 2 * self.horizon, -1),
            "meta": {"seq_len": 2 * self.horizon, "sources": sources},
        }

    def _decode_action_camera(self, tokens, sources):
        return (_routed_linear(self.action_expert.action_decoders, tokens[:, :self.horizon], self._action_routes(sources)),
                self.action_expert.camera_decoder(tokens[:, self.horizon:]))

    def _build_mot_attention_mask(self, pre_states, seq_lens, device):
        if list(pre_states) != ["latent", "video", "action"]:
            raise ValueError("Disentangled Stage I always uses latent/video/action expert order")
        if seq_lens["latent"] != 2 * self.horizon + self.sink_tokens or seq_lens["action"] != 2 * self.horizon:
            raise ValueError("Grouped token lengths do not match the configured topology")
        return build_disentangled_attention_mask(
            horizon=self.horizon, sink_tokens=self.sink_tokens,
            video_seq_len=seq_lens["video"],
            video_tokens_per_frame=int(pre_states["video"]["meta"]["tokens_per_frame"]),
            latent_keep=pre_states["latent"].get("latent_keep"), device=device,
            drop_sink=bool(pre_states["latent"].get("drop_sink", False)),
            drop_motion=bool(pre_states["latent"].get("drop_motion", False)),
            drop_camera=bool(pre_states["latent"].get("drop_camera", False)),
            video_latent_self_attention=not bool(getattr(self.mot, "video_latent_cross_attention", {})))

    def _video_latent_ca_mask(self, pre_states):
        video, latent = pre_states["video"], pre_states["latent"]
        b, nv = video["tokens"].shape[:2]
        nz = latent["tokens"].shape[1]
        mask = torch.ones(b, nv, nz, dtype=torch.bool, device=video["tokens"].device)
        mask[:, :int(video["meta"]["tokens_per_frame"])] = False
        keep = latent.get("latent_keep")
        if keep is not None:
            mask &= torch.as_tensor(keep, device=mask.device, dtype=torch.bool)[:, None, None]
        if latent.get("drop_motion", False):
            mask[:, :, self.group_slices["motion"]] = False
        if latent.get("drop_camera", False):
            mask[:, :, self.group_slices["camera"]] = False
        if latent.get("drop_sink", False) and "sink" in self.group_slices:
            mask[:, :, self.group_slices["sink"]] = False
        return mask

    def _run_mot(self, pre_states, context, context_mask):
        if not getattr(self.mot, "video_latent_cross_attention", {}):
            return super()._run_mot(pre_states, context, context_mask)
        lengths = {name: state["tokens"].shape[1] for name, state in pre_states.items()}
        return self.mot(
            embeds_all={name: state["tokens"] for name, state in pre_states.items()},
            **mot_mask_kwargs(self, pre_states, lengths, context.device),
            freqs_all={name: state["freqs"] for name, state in pre_states.items()},
            context_all={name: context_payload(state) for name, state in pre_states.items()},
            t_mod_all={name: state["t_mod"] for name, state in pre_states.items()},
            video_latent_attention_mask=self._video_latent_ca_mask(pre_states),
            **({"video_history": pre_states["video"]["history"]}
               if pre_states["video"].get("history") is not None else {}))

    def split_latent_groups(self, world_latent):
        if world_latent.shape[1:] != (2 * self.horizon + self.sink_tokens, self.cfg.world_latent_dim):
            raise ValueError("Invalid grouped latent shape")
        return {name: world_latent[:, section] for name, section in self.group_slices.items()}

    def extract_latent_groups(self, batch, detach=True, *, featuremask_motion=False, mask_seed=42,
                              featuremask_mode=None, motion_zero_region=None):
        self._featuremask_diagnostics = None
        mode = self._resolve_featuremask_mode(featuremask_mode, featuremask_motion)
        if motion_zero_region is not None and (self.training or mode != 'dual' or motion_zero_region != 'top-left-quarter'):
            raise ValueError('Motion region ablation requires eval mode, dual masks and top-left-quarter')
        if getattr(self, "long_sequence_options", None) is not None:
            from .long_sequence import encode_chunked_teacher
            latent, _, _, _ = encode_chunked_teacher(self, batch, detach=detach, mode=mode,
                seed=mask_seed, motion_zero_region=motion_zero_region)
            return self.split_latent_groups(latent)
        if mode == "dual":
            latent, _, _, _ = self._dual_teacher_latent(batch, detach=detach, seed=mask_seed,
                                                      motion_zero_region=motion_zero_region)
            return self.split_latent_groups(latent)
        if mode == "none" and featuremask_mode is not None:
            latent, _, _, _ = super()._teacher_latent(batch, detach=detach)
            return self.split_latent_groups(latent)
        if mode == "motion":
            if self.training:
                raise ValueError("Explicit inference featuremask requires eval mode")
            batch = self.prepare_featuremask_batch(batch)
            features, _, count, transitions = self._featuremask_inputs(batch)
            masked, diagnostics = self._make_featuremask(batch, features, seed=mask_seed)
            latent = self.compressor(None, None, count, transitions,
                                     feature_sources=features, motion_feature_sources=masked)
            self._featuremask_diagnostics = diagnostics
            return self.split_latent_groups(latent.detach() if detach else latent)
        latent, _, _, _ = self._teacher_latent(batch, detach=detach)
        return self.split_latent_groups(latent)

    def _resolve_featuremask_mode(self, mode=None, motion=False):
        if mode is not None and mode not in {"none", "motion", "dual"}:
            raise ValueError("featuremask_mode must be none, motion or dual")
        if motion and mode not in {None, "motion"}:
            raise ValueError("Conflicting motion-only and dual/none featuremask options")
        if motion:
            return "motion"
        if mode is not None:
            return mode
        return "dual" if self.featuremask_options.get("mode") == "dual" else "none"

    def _sample_dual_featuremask(self, batch, *, seed=None):
        from .dual_featuremask import sample_dual_pixel_masks
        required = ("body_mask", "hand_mask", "tcp_center_uv", "tcp_center_valid")
        if any(key not in batch for key in required):
            raise ValueError("Dual featuremask requires identity-validated source-window SAM and TCP center caches")
        if batch["body_mask"].shape[:2] != (batch["obs"].shape[0], batch["future_obs"].shape[1] + 1):
            raise ValueError("SAM/TCP masks do not match the source RGB window")
        if tuple(batch["body_mask"].shape[-2:]) != tuple(batch["obs"].shape[-2:]):
            raise ValueError("Dual masks must use the source RGB pixel coordinates")
        options = {key: self.featuremask_options[key] for key in
                   ("rectangle_fraction", "beta_alpha", "beta_beta", "sigma", "floor", "block_size")
                   if key in self.featuremask_options}
        geometry = batch.get("_featuremask_geometry")
        # The worker geometry carries the same window's validated padding on
        # CPU. Reading the device-side copy here would synchronize all preceding
        # VFM work only to recover a few bytes of unchanged metadata.
        image_is_pad = batch.get("image_is_pad")
        if (geometry is not None and isinstance(image_is_pad, torch.Tensor)
                and image_is_pad.device.type != "cpu"):
            image_is_pad = None
        diagnostics = sample_dual_pixel_masks(
            batch["body_mask"], batch["hand_mask"], batch["tcp_center_uv"], batch["tcp_center_valid"],
            image_is_pad=image_is_pad, seed=seed, geometry=geometry, **options)
        unknown = batch.get("tcp_center_unknown_confidence_count")
        if unknown is not None:
            unknown = torch.as_tensor(unknown).detach().cpu()
            valid = (torch.as_tensor(geometry["valid"]).bool() if geometry is not None else
                     (torch.ones(unknown.shape[:2], dtype=torch.bool) if image_is_pad is None
                      else ~torch.as_tensor(image_is_pad).detach().cpu().bool()))
            diagnostics["stats"]["unknown_center_confidence_fraction"] = (
                ((unknown > 0) & valid[..., None]).sum().float()
                / (valid.sum() * unknown.shape[-1]).clamp_min(1))
        return diagnostics

    def _make_dual_featuremask(self, batch, features, *, seed=None):
        from .dual_featuremask import mask_dual_feature_sources
        diagnostics = self._sample_dual_featuremask(batch, seed=seed)
        motion, camera = mask_dual_feature_sources(features, diagnostics,
            motion_only=bool(getattr(self, "motion_only", False)))
        return motion, camera, diagnostics

    def _dual_teacher_latent(self, batch, detach, seed=None, motion_zero_region=None):
        if getattr(self, "long_sequence_options", None) is not None:
            from .long_sequence import encode_chunked_teacher
            return encode_chunked_teacher(self, batch, detach=detach, mode="dual", seed=seed,
                                           motion_zero_region=motion_zero_region)
        features, target, count, transitions = self._featuremask_inputs(batch)
        motion, camera, diagnostics = self._make_dual_featuremask(batch, features, seed=seed)
        augment_motion = getattr(self, "_augment_motion_features", None)
        if augment_motion is not None:
            motion = augment_motion(batch, features, motion, diagnostics)
        if motion_zero_region is not None:
            from .motion_featuremask import zero_top_left_features
            motion = zero_top_left_features(motion, batch['future_obs'].shape[1] + 1, *batch['obs'].shape[-2:])
            diagnostics['motion_zero_region'] = motion_zero_region
        z = self.compressor(None, None, count, transitions, feature_sources=features,
                            motion_feature_sources=motion, camera_feature_sources=camera)
        self._featuremask_diagnostics = diagnostics
        return z.detach() if detach else z, target, count, transitions

    def prepare_featuremask_batch(self, batch, active=None):
        del active
        return batch

    def start_online_featuremask(self, device=None):
        del device

    def close_online_featuremask(self):
        pass

    def _featuremask_inputs(self, batch):
        rae, wan, target, count, transitions = self._extract_teacher_inputs(batch)
        if not isinstance(rae, dict) or count != self._expected_action_tokens_from_video_transitions(transitions):
            raise ValueError("Featuremask requires named VFMs and aligned video/action time")
        sources = dict(rae)
        if "wan2_2_vae" in self.compressor.feature_order:
            sources["wan2_2_vae"] = wan
        return sources, (None if target is None else target.detach()), count, transitions

    def _make_featuremask(self, batch, features, *, active=None, seed=None):
        from .motion_featuremask import sample_pixel_masks, mask_feature_sources
        if "body_mask" not in batch or "hand_mask" not in batch:
            raise ValueError("Featuremask requires identity-validated SAM3 body/hand cache")
        expected_frames = batch["future_obs"].shape[1] + 1
        if batch["body_mask"].shape[:2] != (batch["obs"].shape[0], expected_frames):
            raise ValueError("SAM3 masks do not match the source video window")
        if tuple(batch["body_mask"].shape[-2:]) != tuple(batch["obs"].shape[-2:]):
            raise ValueError("SAM3 masks must use the source RGB pixel coordinates")
        options = {key: self.featuremask_options[key] for key in
                   ("fraction", "sigma", "floor", "block_size") if key in self.featuremask_options}
        diagnostics = sample_pixel_masks(batch["body_mask"], batch["hand_mask"], active=active,
                                        image_is_pad=batch.get("image_is_pad"), seed=seed,
                                        geometry=(None if self.featuremask_options.get("mode") == "dual"
                                                  else batch.get("_featuremask_geometry")), **options)
        # Unselected online clips were not audited; do not count them as misses.
        diagnostics["stats"].update(batch.get("_online_mask_stats", {}))
        return mask_feature_sources(features, diagnostics), diagnostics

    def _teacher_latent(self, batch, detach):
        self._featuremask_diagnostics = None
        if getattr(self, "long_sequence_options", None) is not None:
            from .long_sequence import encode_chunked_teacher
            return encode_chunked_teacher(self, batch, detach=detach,
                mode=self._resolve_featuremask_mode(), seed=None if self.training else 42)
        if self.featuremask_options.get("mode") == "dual":
            return self._dual_teacher_latent(batch, detach=detach, seed=None if self.training else 42)
        if not self.training or not self.featuremask_options.get("enabled", False):
            return super()._teacher_latent(batch, detach)
        active = torch.rand(batch["obs"].shape[0]) < float(self.featuremask_options.get("probability", .5))
        batch = self.prepare_featuremask_batch(batch, active=active)
        if "body_mask" not in batch or "hand_mask" not in batch:
            raise ValueError("Featuremask training requires offline cache or enabled online SAM3")
        if not active.any():
            # Online masks are CPU tensors even when Accelerate has already
            # moved padding to CUDA. Keep diagnostics on CPU, like the active
            # path in sample_pixel_masks; never modify the training batch.
            body = torch.as_tensor(batch["body_mask"]).detach().to(device="cpu", dtype=torch.bool)
            hand = torch.as_tensor(batch["hand_mask"]).detach().to(device="cpu", dtype=torch.bool)
            pad = batch.get("image_is_pad")
            geometry = batch.get("_featuremask_geometry")
            valid = (torch.as_tensor(geometry["valid"]).bool() if geometry is not None
                     else torch.ones(body.shape[:2], dtype=torch.bool) if pad is None
                     else ~torch.as_tensor(pad).detach().to(device="cpu", dtype=torch.bool))
            stats = {"enabled_fraction": active.float().mean(), "background_fraction": 0.,
                     "missing_body_fraction": ((~body.flatten(2).any(-1)) & valid).sum().float() / valid.sum().clamp_min(1),
                     "missing_hand_fraction": ((~(hand & body).flatten(2).any(-1)) & valid).sum().float() / valid.sum().clamp_min(1)}
            stats.update({f"tokens/{key}": 0. for key in self.compressor.feature_order})
            stats.update(batch.get("_online_mask_stats", {}))
            self._featuremask_diagnostics = {"active": active, "stats": stats}
            return super()._teacher_latent(batch, detach)
        features, target, count, transitions = self._featuremask_inputs(batch)
        masked, diagnostics = self._make_featuremask(batch, features, active=active)
        z = self.compressor(None, None, count, transitions,
                            feature_sources=features, motion_feature_sources=masked,
                            motion_feature_masks=diagnostics["token_masks"])
        self._featuremask_diagnostics = diagnostics
        return z.detach() if detach else z, target, count, transitions

    @torch.no_grad()
    def extract_latent_groups_comparison(self, batch, body_mask, hand_mask, seed=42):
        """One VFM encode, full baseline Q-Former, and masked motion queries only."""
        if self.training:
            raise ValueError("Featuremask comparison requires eval mode")
        source = dict(batch, body_mask=body_mask, hand_mask=hand_mask)
        features, _, count, transitions = self._featuremask_inputs(source)
        baseline = self.split_latent_groups(self.compressor(None, None, count, transitions,
                                                            feature_sources=features))
        if self.featuremask_options.get("mode") == "dual":
            motion, camera, diagnostics = self._make_dual_featuremask(source, features, seed=seed)
            comparison = self.split_latent_groups(self.compressor(None, None, count, transitions,
                feature_sources=features, motion_feature_sources=motion, camera_feature_sources=camera))
            return baseline, comparison, diagnostics
        masked, diagnostics = self._make_featuremask(source, features, seed=seed)
        comparison = dict(baseline)
        if any(mask.any() for mask in diagnostics["token_masks"].values()):
            comparison["motion"] = self.compressor.motion_from_features(masked)
        return baseline, comparison, diagnostics

    def _targets(self, batch, name, width):
        target = batch[name].to(device=self.device, dtype=torch.float32)
        mask_name = "action_valid_mask" if name == "actions" else "camera_valid_mask"
        valid = batch[mask_name].to(device=self.device, dtype=torch.bool).clone()
        if target.shape[1:] != (self.horizon, width) or valid.shape != target.shape:
            raise ValueError(f"{name}/{mask_name} must be [B,{self.horizon},{width}]")
        if name == "actions":
            if batch.get("action_is_pad") is not None:
                valid &= ~batch["action_is_pad"].to(self.device).bool()[:, :, None]
            if batch.get("action_dim_is_pad") is not None:
                valid &= ~batch["action_dim_is_pad"].to(self.device).bool()[:, None]
        return target.masked_fill(~valid, 0), valid

    def _action_confidence_weights(self, batch, valid):
        """Validate raw component confidence once, then map only the FM weight.

        A confidence-bearing reader must never silently lose its supervision
        weights: without an explicit map its raw confidence is used linearly.
        Legacy batches without a map or confidence retain the exact old loss.
        """
        options = getattr(self.cfg, "disentangled_stage1", None) or {}
        config = options.get("action_confidence_weighting")
        if config is not None:
            if not isinstance(config, Mapping):
                raise ValueError("action_confidence_weighting must be a configuration mapping")
            allowed = {"confidence_weighting", "confidence_threshold", "confidence_growth"}
            if set(config) - allowed:
                raise ValueError(f"Unknown action_confidence_weighting options: {sorted(set(config) - allowed)}")
        confidence = batch.get("action_confidence")
        if confidence is None:
            if config:
                raise ValueError("Configured action_confidence_weighting requires batch['action_confidence']")
            return None
        if (not isinstance(confidence, torch.Tensor) or not confidence.is_floating_point()
                or confidence.shape != valid.shape):
            raise ValueError(f"action_confidence must be floating-point with shape {tuple(valid.shape)}")
        confidence = confidence.to(device=valid.device, dtype=torch.float32)
        if ((~torch.isfinite(confidence)) | (confidence < 0) | (confidence > 1)).any().item():
            raise ValueError("action_confidence must be finite and in [0,1]")
        confidence = confidence.masked_fill(~valid, 0)
        return confidence_loss_weights(confidence, config)

    def _cross_pair_reference_state(self, first, context, context_mask, *, image_condition=None):
        """Build only B's clean visual prefix; native I2V overrides this hook."""
        if image_condition is not None:
            raise ValueError("Legacy reference-only execution does not use native I2V conditions")
        timestep = torch.zeros(len(first), device=first.device, dtype=first.dtype)
        return self._video_pre_dit(first, timestep, context, context_mask)

    def infer_cross_pair_batch(self, *args, **kwargs):
        raise NotImplementedError("Use reference_cross_pair for training or mobridge.transfer for inference")

    def _run_training_mot(self, states, context, context_mask, *, batch, latent):
        """Training-only extension point."""
        return self._run_mot(states, context, context_mask), {}

    def forward(self, batch):
        clock = model_time_kwargs(self, batch)
        context, context_mask, text_dropped = self._batch_context(batch, self.cfg.stage1_text_dropout_prob)
        latent, video_target, _, transitions = self._teacher_latent(batch, detach=False)
        video_pair, current_count = self._sample_video_flow_pair(video_target, transitions)
        if current_count != (0 if getattr(self, "native_i2v", False) else 1):
            raise ValueError("Disentangled Stage I requires exactly one clean first-frame latent")
        actions, action_valid = self._targets(batch, "actions", int(self.cfg.action_dim))
        action_confidence = self._action_confidence_weights(batch, action_valid)
        cameras, camera_valid = self._targets(batch, "camera", 9)
        # Three independent schedule/noise draws. Camera must not reuse action t.
        action_pair = self._sample_action_flow_pair(actions, batch)
        camera_pair = self._sample_flow_pair(cameras)
        keep = torch.ones(latent.shape[0], device=latent.device, dtype=torch.bool)
        if self.training:
            keep = torch.rand(latent.shape[0], device=latent.device) >= self.latent_dropout_prob
        sources = self._sources(batch, latent.shape[0])
        states = {
            "latent": self._latent_pre_state(latent, context, context_mask, keep, **clock),
            "video": self._video_pre_dit(video_pair.noisy, video_pair.timestep, context, context_mask, **clock),
            "action": self._action_camera_pre_state(action_pair.noisy, camera_pair.noisy,
                action_pair.timestep, camera_pair.timestep, context, context_mask, sources, **clock),
        }
        tokens, reused_cross_result = self._run_training_mot(
            states, context, context_mask, batch=batch, latent=latent)
        pred_video = self.video_expert.post_dit(tokens["video"], states["video"])
        pred_action, pred_camera = self._decode_action_camera(tokens["action"], sources)
        loss_video = self._video_flow_loss(pred_video, video_pair.target_velocity,
            video_pair.timestep, current_count, image_is_pad=self._batch_image_is_pad(batch))
        loss_action, action_metrics = self._action_reconstruction_loss(
            pred_action, action_pair, action_valid, action_confidence, batch)
        loss_camera = masked_action_flow_loss(pred_camera, camera_pair.target_velocity,
            camera_valid, self._flow_weight(camera_pair.timestep))
        loss = self.cfg.lambda_video * loss_video + self.cfg.lambda_action * loss_action + self.lambda_camera * loss_camera
        cross_result = dict(reused_cross_result)
        if cross_result:
            loss = loss + cross_result.pop("loss")
        self._raise_if_nonfinite(loss, "disentangled_stage1_loss")
        result = {"loss": loss, "loss_video": loss_video.detach(), "loss_action": loss_action.detach(),
                "loss_camera": loss_camera.detach(), "text_dropped_frac": text_dropped.float().mean(),
                "latent_dropped_frac": (~keep).float().mean()}
        result.update(cross_result)
        result.update(action_metrics)
        for key, value in (getattr(self, "_short_history_diagnostics", None) or {}).items():
            result[key] = torch.as_tensor(value, device=loss.device).detach()
        if 'assumed_static_base' in batch:
            assumed = batch['assumed_static_base'].to(loss.device).bool().reshape(-1)
            agibot = torch.tensor([s == 'agibot' for s in sources], device=loss.device)
            for name, selected in (('assumed', assumed & agibot), ('recorded', ~assumed & agibot)):
                result[f'base_supervision/{name}_fraction'] = selected.float().mean()
                for kind, pred, pair, valid in (('action', pred_action, action_pair, action_valid),
                                                ('camera', pred_camera, camera_pair, camera_valid)):
                    selected_valid = valid & selected[:, None, None]
                    contribution = (self._action_reconstruction_loss(
                        pred.detach(), pair, selected_valid, action_confidence, batch)[0]
                        if kind == 'action' else masked_action_flow_loss(
                            pred.detach(), pair.target_velocity, selected_valid,
                            self._flow_weight(pair.timestep)))
                    result[f'base_supervision/loss_{kind}_{name}_contribution'] = contribution.detach()
        for block, ca in getattr(self.mot, "video_latent_cross_attention", {}).items():
            result[f"video_latent_ca/gate_block{int(block) + 1}"] = ca.gate.detach()
        if getattr(self, "wan_native_preservation", False):
            gates = torch.cat([block.cross_attn.state_gate.detach().float().tanh().flatten()
                               for block in self.video_expert.blocks])
            result["video_state_ca/gate_abs_mean"] = gates.abs().mean()
            result["video_state_ca/gate_abs_max"] = gates.abs().amax()
        if self._featuremask_diagnostics is not None:
            for key, value in self._featuremask_diagnostics["stats"].items():
                result[f"featuremask/{key}"] = torch.as_tensor(value, device=loss.device).detach()
            active = self._featuremask_diagnostics["active"].to(loss.device)
            with torch.no_grad():
                token_error = (pred_video[:, :, current_count:].detach().float() -
                               video_pair.target_velocity[:, :, current_count:].float()).square().mean((1, 3, 4))
                video_pad = self._align_image_pad_to_video_loss(self._batch_image_is_pad(batch),
                    loss_steps=token_error.shape[1], include_initial_video_step=current_count == 0)
                if video_pad is None:
                    video_per_sample = token_error.mean(1)
                else:
                    video_pad = video_pad.to(token_error.device)
                    video_per_sample = token_error.masked_fill(video_pad, 0).sum(1) / (~video_pad).sum(1).clamp_min(1)
                video_per_sample *= self._flow_weight(video_pair.timestep).reshape(-1)
            for name, selected in (("masked", active), ("original", ~active)):
                result[f"featuremask/loss_video_{name}"] = (video_per_sample * selected).mean()
                # Contributions use the same full-microbatch denominator as
                # the actual action/camera objective (not a second model pass).
                for kind, pred, pair, valid in (("action", pred_action, action_pair, action_valid),
                                                 ("camera", pred_camera, camera_pair, camera_valid)):
                    selected_valid = valid & selected[:, None, None]
                    contribution = (self._action_reconstruction_loss(
                        pred.detach(), pair, selected_valid, action_confidence, batch)[0]
                        if kind == "action" else masked_action_flow_loss(
                            pred.detach(), pair.target_velocity, selected_valid,
                            self._flow_weight(pair.timestep)))
                    result[f"featuremask/loss_{kind}_{name}"] = contribution.detach()
        return result

    def training_loss(self, sample, tiled=False):
        del tiled
        out = self.forward(sample)
        sources = self._sources(sample, sample["context"].shape[0])
        logs = {key: value.detach() for key, value in out.items() if key != "loss"}
        for name in self._source_interface_routes():
            logs[f"source_frac/{name}"] = out["loss"].new_tensor(sources.count(name) / len(sources))
        return out["loss"], logs

    def load_checkpoint(self, path, optimizer=None, strict=True):
        del optimizer, strict
        from mobridge.checkpoint import load_weights
        return load_weights(self, path)

    def _encode_inference_first_frame(self, obs, supplied=None, image_condition=None):
        if image_condition is not None:
            raise ValueError("Native I2V image conditions cannot be used by a legacy task")
        return (self.wan_vae.encode_first_frame(obs.to(self.device))
                if supplied is None else supplied.to(self.device))

    @torch.no_grad()
    def infer_cfg_comparison(self, batch, *, latent_groups, num_inference_steps=10, seed=42,
                             first_frame_latents=None, image_condition=None, source_frame_times_sec=None):
        """Four independent ODE paths using additive full-condition guidance.

        At the initial shared noisy state only three unique condition forwards
        are needed. Later steps require eight: 1 + 2 + 2 + 3 branches.
        v = v11 + (text_cfg-1)*(v11-v01) + (latent_cfg-1)*(v11-v10).
        Never reuse scores evaluated on another trajectory's x_t.
        """
        if self.training:
            raise ValueError("CFG comparison requires eval mode")
        if set(latent_groups) != set(self.group_slices):
            raise ValueError(f"Expected latent groups {list(self.group_slices)}")
        z = torch.cat([latent_groups[k] for k in self.group_slices], dim=1).to(self.device)
        self.split_latent_groups(z)
        positive, positive_mask, _ = self._batch_context(batch, 0.0)
        b = positive.shape[0]
        clock = model_time_kwargs(self, batch, frame_times_sec=source_frame_times_sec,
                                  batch_size=b, external_latent=True)
        negative_batch = dict(batch, context=batch["empty_context"], context_mask=batch["empty_context_mask"])
        if negative_batch["context"].shape[0] == 1 and b > 1:
            negative_batch["context"] = negative_batch["context"].expand(b, -1, -1)
            negative_batch["context_mask"] = negative_batch["context_mask"].expand(b, -1)
        negative, negative_mask, _ = self._batch_context(negative_batch, 0.0)
        # Empty and positive caches may have different sequence lengths.
        length = max(positive.shape[1], negative.shape[1])
        def pad(context, mask):
            n = length - context.shape[1]
            return (torch.nn.functional.pad(context, (0, 0, 0, n)),
                    torch.nn.functional.pad(mask, (0, n), value=False))
        positive, positive_mask = pad(positive, positive_mask)
        negative, negative_mask = pad(negative, negative_mask)
        sources = self._sources(batch, b)
        first = self._encode_inference_first_frame(
            inference_decoder_obs(self, batch), first_frame_latents, image_condition)
        if first.ndim != 5 or first.shape[2] != 1:
            raise ValueError("first_frame_latents must be [B,C,1,H,W]")
        if z.shape[0] != b or first.shape[0] != b:
            raise ValueError("Latent, context and first-frame batches must match")
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        def noise(shape):
            return torch.randn(shape, generator=generator, device=self.device, dtype=torch.float32)
        transitions = self.horizon // (self.cfg.video_sample_stride * self.cfg.vae_temporal_downsample_factor)
        video = noise((b, first.shape[1], transitions + 1, *first.shape[3:]))
        if not getattr(self, "native_i2v", False):
            video[:, :, :1] = first
        action = self._sanitize_action_state(noise((b, self.horizon, self.cfg.action_dim)), sources)
        camera = noise((b, self.horizon, 9))
        streams = [torch.cat([value] * 4) for value in (video, action, camera)]
        timesteps, deltas = self._build_inference_schedule(num_inference_steps, device=self.device, dtype=torch.float32)
        for step, (timestep, delta) in enumerate(zip(timesteps, deltas)):
            # Entries are (trajectory index, text present, latent present).
            branches = [(0, True, True), (0, False, True), (0, True, False)] if step == 0 else [
                (0, True, True), (1, True, True), (1, True, False),
                (2, True, True), (2, False, True),
                (3, True, True), (3, False, True), (3, True, False)]
            ctx = torch.cat([positive if txt else negative for _, txt, _ in branches])
            mask = torch.cat([positive_mask if txt else negative_mask for _, txt, _ in branches])
            keep = torch.tensor([present for _, _, present in branches], device=self.device).repeat_interleave(b)
            packed = [torch.cat([value[i*b:(i+1)*b] for i, _, _ in branches]) for value in streams]
            repeated_sources = sources * len(branches)
            repeated_clock = {key: torch.cat([value] * len(branches), dim=0) for key, value in clock.items()}
            t = timestep.expand(b * len(branches))
            states = {
                "latent": self._latent_pre_state(torch.cat([z] * len(branches)), ctx, mask, keep, **repeated_clock),
                "video": self._video_pre_dit(packed[0], t, ctx, mask, **repeated_clock),
                "action": self._action_camera_pre_state(packed[1], packed[2], t, t, ctx, mask, repeated_sources, **repeated_clock),
            }
            tokens = self._run_mot(states, ctx, mask)
            va, vc = self._decode_action_camera(tokens["action"], repeated_sources)
            vv = self.video_expert.post_dit(tokens["video"], states["video"])
            for index, velocity in enumerate((vv, va, vc)):
                values = velocity.split(b)
                base, pl, nl, pt, nt, pj, njt, njl = (
                    (values[0], values[0], values[2], values[0], values[1],
                     values[0], values[1], values[2]) if step == 0 else values)
                guided = torch.cat([base, pl + 4.0 * (pl - nl), pt + 4.0 * (pt - nt),
                                    pj + 4.0 * (pj - njt) + 4.0 * (pj - njl)])
                streams[index] = self._flow_step(streams[index], guided, delta)
            streams[1] = self._sanitize_action_state(streams[1], sources * 4)
            if not getattr(self, "native_i2v", False):
                streams[0][:, :, :1] = torch.cat([first] * 4)
        outputs = {}
        playback_fps = (video_frame_rates(clock["frame_times_sec"],
            video_sample_stride=self.cfg.video_sample_stride) if clock else None)
        for i, name in enumerate(("text1_latent1", "text1_latent5", "text5_latent1", "text5_latent5")):
            v, a, c = [value[i*b:(i+1)*b] for value in streams]
            outputs[name] = dict(video=self._decode_video_latents(v), video_latents=v.cpu(),
                action=a.cpu(), action_normalized=a.cpu(), camera=c.cpu(), camera_normalized=c.cpu(),
                world_latent=z.cpu(), uses_teacher_latent=False, privileged_action_uses_teacher_latent=False)
            if clock:
                outputs[name].update(physical_time=model_time_config(self),
                                     source_frame_times_sec=clock["frame_times_sec"].cpu(),
                                     video_fps=playback_fps)
        return outputs

    @torch.no_grad()
    def infer_eval_batch(self, batch, num_inference_steps=20, seed=42,
                         condition_on_clean_first_frame=True, clean_first_frame_obs=None,
                         clean_first_frame_proprio=None, clean_first_frame_embodiment_id=None,
                         clean_first_frame_action_space_id=None, override_clean_first_frame_proprio=False,
                         predict_human_motion=False, predict_video=True, predict_action=True,
                         guidance_scale=1.0, guidance_condition="text", *, predict_camera=True,
                         latent_groups=None, world_latent=None, drop_sink=False,
                         motion_guidance_scale=1., first_frame_latents=None,
                         featuremask_mode=None, mask_seed=42, drop_camera=False, image_condition=None,
                         source_frame_times_sec=None, camera_guidance_scale=1., initial_noise=None):
        if not math.isfinite(motion_guidance_scale) or motion_guidance_scale < 0:
            raise ValueError('Motion CFG must be finite and nonnegative')
        if not math.isfinite(camera_guidance_scale) or camera_guidance_scale < 0:
            raise ValueError('Camera CFG must be finite and nonnegative')
        if (motion_guidance_scale != 1 or camera_guidance_scale != 1) and guidance_condition != 'text':
            raise ValueError('Separate motion/camera guidance requires text guidance_condition')
        if predict_human_motion or not condition_on_clean_first_frame:
            raise ValueError("This topology requires clean first-frame conditioning and no human-motion expert")
        if latent_groups is not None and world_latent is not None:
            raise ValueError("Pass latent_groups or world_latent, not both")
        teacher_used = latent_groups is None and world_latent is None
        clock = model_time_kwargs(self, batch, frame_times_sec=source_frame_times_sec,
                                  external_latent=not teacher_used)
        if teacher_used:
            mode = self._resolve_featuremask_mode(featuremask_mode)
            if mode != "none" or featuremask_mode is not None or highres_dualview(self):
                groups = self.extract_latent_groups(batch, detach=True, featuremask_mode=mode, mask_seed=mask_seed)
                world_latent = torch.cat([groups[name] for name in self.group_slices], dim=1)
            else:
                world_latent, _, _, _ = self._teacher_latent(batch, detach=True)
        elif latent_groups is not None:
            if set(latent_groups) != set(self.group_slices):
                raise ValueError(f"Expected latent groups {list(self.group_slices)}")
            world_latent = torch.cat([latent_groups[name] for name in self.group_slices], dim=1)
        world_latent = world_latent.to(self.device)
        self.split_latent_groups(world_latent)
        condition = dict(batch)
        if clean_first_frame_obs is not None:
            condition["obs"] = clean_first_frame_obs
        if override_clean_first_frame_proprio or clean_first_frame_proprio is not None:
            condition["proprio"] = clean_first_frame_proprio
        if clean_first_frame_action_space_id is not None:
            condition["source"] = str(clean_first_frame_action_space_id)
            if self.cfg.use_embodiment_context and clean_first_frame_embodiment_id is None:
                # A source batch may carry an explicit ID. Retargeting must
                # infer the new target's body instead of retaining that ID.
                condition.pop("embodiment_id", None)
        if clean_first_frame_embodiment_id is not None:
            condition["embodiment_id"] = clean_first_frame_embodiment_id
        context, context_mask, _ = self._batch_context(condition, 0.0)
        sources = self._sources(condition, context.shape[0])
        first = self._encode_inference_first_frame(
            inference_decoder_obs(self, batch, clean_first_frame_obs), first_frame_latents, image_condition)
        if world_latent.shape[0] != first.shape[0]:
            raise ValueError("Latent and first-frame batches must match")
        if initial_noise is not None and (not predict_video or set(initial_noise) != {"video", "action", "camera"}):
            raise ValueError("External initial noise requires all three video/action/camera streams and predict_video.")
        generator = None if initial_noise is not None or seed is None else torch.Generator(device="cpu").manual_seed(int(seed))

        def noise(name, shape):
            if initial_noise is not None:
                x = initial_noise[name]
                if not isinstance(x, torch.Tensor) or x.dtype != torch.float32 or tuple(x.shape) != shape:
                    raise ValueError(f"Invalid initial {name} noise; expected FP32 {shape}")
                return x.to(device=self.device, copy=True)
            return torch.randn(shape, generator=generator, device="cpu", dtype=torch.float32).to(self.device)

        b = first.shape[0]
        transitions = self.horizon // (self.cfg.video_sample_stride * self.cfg.vae_temporal_downsample_factor)
        video = noise("video", (b, first.shape[1], transitions + 1, *first.shape[3:])) if predict_video else first.float().clone()
        if not getattr(self, "native_i2v", False):
            video[:, :, :1] = first
        action = self._sanitize_action_state(noise("action", (b, self.horizon, self.cfg.action_dim)), sources)
        camera = noise("camera", (b, self.horizon, 9))
        timesteps, deltas = self._build_inference_schedule(num_inference_steps,
            device=self.device, dtype=torch.float32)
        use_cfg = float(guidance_scale) != 1.0
        negative_context, negative_mask = context, context_mask
        if use_cfg:
            if guidance_condition == "text":
                negative = dict(condition)
                negative["context"] = condition["empty_context"]
                negative["context_mask"] = condition["empty_context_mask"]
                if negative["context"].shape[0] == 1 and b > 1:
                    negative["context"] = negative["context"].expand(b, -1, -1)
                    negative["context_mask"] = negative["context_mask"].expand(b, -1)
                negative_context, negative_mask, _ = self._batch_context(negative, 0.0)
            elif guidance_condition not in {"latent", "world_latent", "motion_latent"}:
                raise ValueError("CFG supports text or the complete latent package, not individual latent groups")

        def velocity(timestep, ctx, ctx_mask, keep, drop_motion=False, drop_camera_for_cfg=False):
            t = timestep.expand(b)
            states = {
                "latent": self._latent_pre_state(world_latent, ctx, ctx_mask, keep, **clock),
                "video": self._video_pre_dit(video, t if predict_video else torch.zeros_like(t), ctx, ctx_mask, **clock),
                "action": self._action_camera_pre_state(action, camera, t, t, ctx, ctx_mask, sources, **clock),
            }
            # Shared by conditional and unconditional CFG branches.
            states["latent"]["drop_sink"] = bool(drop_sink)
            states["latent"]["drop_motion"] = bool(drop_motion)
            states["latent"]["drop_camera"] = bool(drop_camera or drop_camera_for_cfg)
            tokens = self._run_mot(states, ctx, ctx_mask)
            va, vc = self._decode_action_camera(tokens["action"], sources)
            vv = self.video_expert.post_dit(tokens["video"], states["video"]) if predict_video else None
            return vv, va, vc

        for timestep, delta in zip(timesteps, deltas):
            pred = velocity(timestep, context, context_mask, None)
            full = pred
            if use_cfg:
                keep = None if guidance_condition == "text" else torch.zeros(b, device=self.device, dtype=torch.bool)
                neg = velocity(timestep, negative_context, negative_mask, keep)
                pred = tuple(None if pos is None else uncond + guidance_scale * (pos - uncond)
                             for pos, uncond in zip(pred, neg))
            if motion_guidance_scale != 1:
                no_motion = velocity(timestep, context, context_mask, None, drop_motion=True)
                pred = tuple(None if pos is None else pos + (motion_guidance_scale-1)*(f-n)
                             for pos, f, n in zip(pred, full, no_motion))
            if camera_guidance_scale != 1:
                no_camera = velocity(timestep, context, context_mask, None, drop_camera_for_cfg=True)
                pred = tuple(None if pos is None else pos + (camera_guidance_scale-1)*(f-n)
                             for pos, f, n in zip(pred, full, no_camera))
            if predict_video:
                video = self._flow_step(video, pred[0], delta)
                if not getattr(self, "native_i2v", False):
                    video[:, :, :1] = first
            if predict_action:
                action = self._sanitize_action_state(self._flow_step(action, pred[1], delta), sources)
            if predict_camera:
                camera = self._flow_step(camera, pred[2], delta)
        groups = {name: value.detach().cpu() for name, value in self.split_latent_groups(world_latent).items()}
        result = {
            "video": self._decode_video_latents(video) if predict_video else None,
            "video_latents": video.detach().cpu(),
            # Dataset owns normalization; these aliases intentionally remain in
            # normalized coordinates. Evaluation must use dataset statistics.
            "action": action.detach().cpu() if predict_action else None,
            "action_normalized": action.detach().cpu() if predict_action else None,
            "camera": camera.detach().cpu() if predict_camera else None,
            "camera_normalized": camera.detach().cpu() if predict_camera else None,
            "world_latent": world_latent.detach().cpu(), "latent_groups": groups,
            "drop_sink": bool(drop_sink),
            "drop_camera": bool(drop_camera),
            "uses_teacher_latent": teacher_used,
            "privileged_action_uses_teacher_latent": teacher_used,
        }
        if clock:
            result.update(physical_time=model_time_config(self), source_frame_times_sec=clock["frame_times_sec"].cpu(),
                video_fps=video_frame_rates(clock["frame_times_sec"], video_sample_stride=self.cfg.video_sample_stride,
                    video_is_pad=batch.get("image_is_pad") if teacher_used else None))
        return result


def build_disentangled_stage1(cfg):
    """Construct SharedTCPManoFMStage1Model for Stage 1 (13f 256p) or Stage 2 (61f 480p)."""
    validate_stage1_video_augmentation(cfg.stage1_video_augmentation)
    from .long_sequence import long_sequence_config
    from .shared_tcp_mano_fm import SharedTCPManoFMStage1Model, validate_shared_tcp_mano_config
    from .embodiment_routing import source_interface_routes
    from .vfms.wan21_i2v import Wan21I2VCodec
    from .wan22.lora import inject_video_lora
    from mobridge.utils.wan21_assets import bind_wan21_asset_identity

    long_options = long_sequence_config(cfg)
    validate_shared_tcp_mano_config(cfg)
    if not (getattr(cfg, "wan21_i2v", None) or {}).get("enabled", False):
        raise ValueError("MoBridge requires native Wan2.1-I2V conditioning")
    cfg.wan21_i2v = bind_wan21_asset_identity(cfg.wan21_i2v)

    groups = dict(cfg.disentangled_stage1 or {})
    encoder_horizon = int(long_options["encoder_chunk_horizon"]) if long_options else int(cfg.action_horizon)
    expected_horizon = int(long_options["generation_horizon"]) if long_options else 12
    if (cfg.world_latent_dim, cfg.action_dim, cfg.proprio_dim) != (32, 80, 102) or int(cfg.action_horizon) != expected_horizon:
        raise ValueError(f"Expected latent=32, action=80, proprio=102, horizon={expected_horizon}")
    if int(cfg.video_sample_stride) != 1 or int(cfg.vae_temporal_downsample_factor) != 4:
        raise ValueError("MoBridge requires video_sample_stride=1 and vae_temporal_downsample_factor=4")
    if int(cfg.max_action_horizon) < int(cfg.action_horizon):
        raise ValueError("max_action_horizon must cover action_horizon")
    if (int(groups.get("motion_tokens", encoder_horizon)) != encoder_horizon
            or int(groups.get("camera_tokens", encoder_horizon)) != encoder_horizon):
        raise ValueError("motion_tokens and camera_tokens must equal the encoder chunk horizon (12)")
    source_set = set(source_interface_routes(cfg))
    if not cfg.routed_action_io or source_set != {"agibot", "egodex", "egovid", "realsource", "galaxea_r1lite"}:
        raise ValueError("MoBridge requires routed five-source action/embodiment interfaces")
    if physical_time_config(groups.get("physical_time"),
                            expected_compression=int(cfg.vae_temporal_downsample_factor)) is None:
        raise ValueError("MoBridge requires physical_time / wan_native_grid_v1 configuration")
    if not cfg.load_action_expert or not cfg.action_can_see_latent:
        raise ValueError("MoBridge requires the action expert with motion-latent visibility")
    if (cfg.world_latent_normalization or {}).get("enabled", False):
        raise ValueError("MoBridge uses unnormalized grouped teacher latents")

    vfm_options = dict(cfg.vfms or {})
    wan_key = "wan2_2_vae" if "wan2_2_vae" in vfm_options else "wan_vae"
    vfm_options[wan_key] = dict(vfm_options.get(wan_key, {}), encoder_only=True)
    rae, wan_vfm, enabled = _build_vfms(vfm_options)
    vision_names = [name for name in enabled if name != "wan2_2_vae"]
    primary = vision_names[0] if vision_names else "vision"
    compressor = GroupedQFormerCompressor(
        rae_dim=int(rae[primary].feature_dim) if vision_names else None,
        wan_dim=int(cfg.wan_feature_dim) if "wan2_2_vae" in enabled else None,
        hidden_dim=cfg.hidden_dim, output_dim=cfg.world_latent_dim,
        num_layers=cfg.compressor_num_layers, nheads=cfg.compressor_num_heads,
        dim_feedforward=cfg.compressor_ffn_dim,
        action_horizon=encoder_horizon, sink_tokens=int(groups.get("sink_tokens", 0)),
        video_sample_stride=cfg.video_sample_stride,
        vae_temporal_downsample_factor=cfg.vae_temporal_downsample_factor,
        vae_patch_size=cfg.vae_patch_size, primary_vision_name=primary,
        extra_vision_dims={name: int(rae[name].feature_dim) for name in vision_names[1:]},
        feature_order=enabled,
    )
    latent, video, action, mot = _build_fastwam_dit_mot(cfg, load_action_expert=True)
    lora = dict(getattr(cfg, "video_lora", None) or {})
    if not lora.get("enabled", False):
        raise ValueError("MoBridge requires VideoDiT LoRA")
    inject_video_lora(video, **{key: value for key, value in lora.items() if key != "enabled"})

    probe = next(action.parameters())
    compressor = compressor.to(device=probe.device, dtype=probe.dtype)
    proprio = nn.ModuleDict({
        name: nn.Linear(cfg.proprio_dim, cfg.text_dim) for name in cfg.action_space_ids
    }).to(device=probe.device, dtype=probe.dtype)

    i2v = dict(cfg.wan21_i2v)
    wan_codec = Wan21I2VCodec(
        model_path=i2v["checkpoint_dir"],
        device=i2v.get("device", str(probe.device)),
        torch_dtype=probe.dtype,
        encode_batch_size=int(i2v.get("encode_batch_size", 0)),
        clip_batch_size=int(i2v.get("clip_batch_size", 0)),
    )
    model = SharedTCPManoFMStage1Model(cfg, rae, wan_codec, compressor, latent, video, action, mot, proprio)
    model.wan_vfm = wan_vfm.requires_grad_(False).eval()
    return model
