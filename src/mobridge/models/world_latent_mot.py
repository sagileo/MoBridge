"""Core MoBridge Mixture-of-Transformers (MoT) model base and builder."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from mobridge.core import (
    ActionNormalizer,
    FlowMatchingPair,
    WorldLatentNormalizer,
    append_context_token,
    apply_context_dropout,
    sample_wan_flow_matching_pair,
    wan_training_weight,
)
from mobridge.models.compressor import QFormerCompressor
from mobridge.models.fastwam_init import default_fastwam_dit_configs, load_wan22_video_expert
from mobridge.models.mot import (
    build_causal_expert_mask,
    build_latent_video_action_training_mask,
)
from mobridge.models.vfms import (
    DinoVideoWrapper,
    VJEPA21Wrapper,
    Wan22VAEWrapper,
)
from mobridge.models.video_augmentation import (
    make_stage1_dual_views,
    validate_stage1_video_augmentation,
)


class _TrainableParameterView:
    """Expose trainable MoT/compressor parameters (excluding frozen VFMs & proprio)."""

    def __init__(self, root: nn.Module):
        self.root = root

    def _trainable_modules(self):
        for attr in ("mot", "compressor"):
            module = getattr(self.root, attr, None)
            if module is not None:
                yield from module.parameters()

    def parameters(self, recurse: bool = True):
        del recurse
        return (param for param in self._trainable_modules() if param.requires_grad)

    def train(self, mode: bool = True):
        for attr in ("mot", "compressor"):
            module = getattr(self.root, attr, None)
            if module is not None:
                module.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def requires_grad_(self, requires_grad: bool = True):
        for param in self._trainable_modules():
            param.requires_grad = requires_grad
        return self


@dataclass
class WorldLatentMoTConfig:
    world_latent_dim: int = 32
    action_dim: int = 80
    proprio_dim: int = 102
    action_horizon: int = 60
    max_action_horizon: int = 60
    text_dim: int = 4096
    hidden_dim: int = 1024
    video_sample_stride: int = 1
    vae_temporal_downsample_factor: int = 4
    lambda_video: float = 1.0
    lambda_action: float = 1.0
    load_action_expert: bool = True
    action_can_see_latent: bool = True
    disentangled_stage1: dict[str, Any] | None = None
    wan21_i2v: dict[str, Any] | None = None
    video_lora: dict[str, Any] | None = None
    flow_train_shift: float = 5.0
    flow_num_train_timesteps: int = 1000
    stage1_text_dropout_prob: float = 0.1
    stage1_video_augmentation: dict[str, Any] | None = None
    rae_feature_dim: int = 1024
    vision_feature_dim: int | None = None
    wan_feature_dim: int = 48
    compressor_num_layers: int = 6
    compressor_num_heads: int = 8
    compressor_ffn_dim: int = 2048
    vae_patch_size: int = 2
    rope_latent_spatial_sentinel: float = -2.0
    rope_action_spatial_sentinel: float = -1.0
    use_embodiment_context: bool = True
    num_embodiment_embeddings: int = 4
    default_embodiment_id: int = 0
    embodiment_source_ids: dict[str, int] | None = None
    routed_action_io: bool = True
    action_space_ids: list[str] | None = None
    world_latent_normalization: dict[str, Any] | None = None
    vfms: dict[str, Any] | None = None
    fastwam_initialization: dict[str, Any] | None = None


def _freeze(module: nn.Module) -> None:
    module.eval()
    for param in module.parameters():
        param.requires_grad = False


def _set_trainable(module: nn.Module, trainable: bool) -> None:
    module.train(bool(trainable))
    for param in module.parameters():
        param.requires_grad = bool(trainable)


class WorldLatentMoTBase(nn.Module):
    expert_order = ["latent", "video", "action"]
    default_action_can_see_latent = True
    source_metric_names = ("egodex", "egovid", "agibot", "realsource", "galaxea_r1lite")

    def _action_can_see_latent(self) -> bool:
        configured = self.cfg.action_can_see_latent
        if configured is None:
            return bool(self.default_action_can_see_latent)
        return bool(configured)

    def __init__(
        self,
        cfg: WorldLatentMoTConfig,
        raev2: nn.Module,
        wan_vae: nn.Module,
        compressor: QFormerCompressor,
        latent_expert: nn.Module,
        video_expert: nn.Module,
        action_expert: nn.Module | None,
        mot: nn.Module,
        proprio_encoder: nn.Module | None = None,
        action_normalizer: ActionNormalizer | None = None,
        world_latent_normalizer: WorldLatentNormalizer | None = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.stage1_video_augmentation = validate_stage1_video_augmentation(
            cfg.stage1_video_augmentation
        )
        self.raev2 = raev2
        self.wan_vae = wan_vae
        self.compressor = compressor
        self.latent_expert = latent_expert
        self.video_expert = video_expert
        self.action_expert = action_expert
        self.mot = mot
        self.proprio_encoder = proprio_encoder
        self.action_normalizer = action_normalizer or ActionNormalizer(
            mean=torch.zeros(cfg.action_dim), std=torch.ones(cfg.action_dim)
        )
        self.world_latent_normalizer = world_latent_normalizer or WorldLatentNormalizer(
            dim=cfg.world_latent_dim, enabled=False
        )
        self.expert_order = list(getattr(self.mot, "expert_order", self.expert_order))

        if bool(self.cfg.use_embodiment_context):
            self._initialize_embodiment_embedding()

        _freeze(self.raev2)
        _freeze(self.wan_vae)
        self.dit = _TrainableParameterView(self)

    def _world_latent_normalizer_module(self) -> WorldLatentNormalizer:
        normalizer = getattr(self, "world_latent_normalizer", None)
        if normalizer is None:
            normalizer = WorldLatentNormalizer(dim=int(self.cfg.world_latent_dim), enabled=False)
            self.world_latent_normalizer = normalizer
        return normalizer

    def _initialize_embodiment_embedding(self) -> None:
        count = int(self.cfg.num_embodiment_embeddings)
        if count <= 0:
            raise ValueError(f"num_embodiment_embeddings must be positive, got {count}")
        default_id = int(self.cfg.default_embodiment_id)
        if default_id < 0 or default_id >= count:
            raise ValueError(f"default_embodiment_id={default_id} must be in [0,{count})")
        if hasattr(self.mot, "embodiment_embedding"):
            embedding = self.mot.embodiment_embedding
            if embedding.num_embeddings != count or embedding.embedding_dim != int(self.cfg.text_dim):
                raise ValueError(
                    "Existing embodiment embedding shape mismatch: "
                    f"{embedding.num_embeddings}x{embedding.embedding_dim} vs {count}x{self.cfg.text_dim}"
                )
            return
        probe = next(self.mot.parameters(), None)
        embedding = nn.Embedding(count, int(self.cfg.text_dim))
        nn.init.normal_(embedding.weight, mean=0.0, std=float(self.cfg.text_dim) ** -0.5)
        if probe is not None:
            embedding = embedding.to(device=probe.device, dtype=probe.dtype)
        self.mot.add_module("embodiment_embedding", embedding)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _batch_embodiment_ids(self, batch: dict[str, Any], batch_size: int) -> torch.Tensor:
        explicit = batch.get("embodiment_id")
        if explicit is not None:
            ids = torch.as_tensor(explicit, device=self.device, dtype=torch.long)
            if ids.ndim == 0:
                ids = ids.expand(batch_size)
            elif ids.ndim == 1 and ids.shape[0] == 1 and batch_size > 1:
                ids = ids.expand(batch_size)
            elif ids.ndim != 1 or ids.shape[0] != batch_size:
                raise ValueError(f"embodiment_id must be scalar or [{batch_size}], got {tuple(ids.shape)}")
        else:
            source = batch.get("source")
            if isinstance(source, (list, tuple)):
                unique = {str(item) for item in source}
                if len(unique) > 1:
                    raise ValueError(f"embodiment conditioning requires a homogeneous source batch, got {sorted(unique)}")
                source = next(iter(unique), None)
            mapping = dict(self.cfg.embodiment_source_ids or {})
            embodiment_id = mapping.get(str(source), int(self.cfg.default_embodiment_id))
            ids = torch.full((batch_size,), int(embodiment_id), device=self.device, dtype=torch.long)
        count = int(self.cfg.num_embodiment_embeddings)
        if bool(((ids < -1) | (ids >= count)).any().item()):
            raise ValueError(f"embodiment ids must be -1 (masked) or in [0,{count}), got {ids.tolist()}")
        return ids

    def _prepend_embodiment_context(
        self,
        batch: dict[str, Any],
        context: torch.Tensor,
        context_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not bool(self.cfg.use_embodiment_context):
            return context, context_mask
        embedding = getattr(self.mot, "embodiment_embedding", None)
        if embedding is None:
            raise RuntimeError("use_embodiment_context=True but MoT has no embodiment_embedding")
        ids = self._batch_embodiment_ids(batch, int(context.shape[0]))
        active = ids >= 0
        lookup_ids = ids.clamp_min(0)
        token = embedding(lookup_ids).to(dtype=context.dtype) * active[:, None].to(dtype=context.dtype)
        context = torch.cat([token.unsqueeze(1), context], dim=1)
        context_mask = torch.cat([active.unsqueeze(1), context_mask], dim=1)
        return context, context_mask

    def _extract_teacher_inputs(
        self, batch: dict[str, Any]
    ) -> tuple[
        torch.Tensor | dict[str, torch.Tensor],
        torch.Tensor,
        torch.Tensor | None,
        int,
        int,
    ]:
        obs = torch.nan_to_num(batch["obs"].to(device=self.device), nan=0.0, posinf=0.0, neginf=0.0)
        future_obs = torch.nan_to_num(batch["future_obs"].to(device=self.device), nan=0.0, posinf=0.0, neginf=0.0)
        augmentation_cfg = getattr(self, "stage1_video_augmentation", None)
        if augmentation_cfg is None:
            augmentation_cfg = validate_stage1_video_augmentation(
                getattr(self.cfg, "stage1_video_augmentation", None)
            )
            self.stage1_video_augmentation = augmentation_cfg
        augmentation_enabled = bool(self.training and augmentation_cfg.get("enabled", False))
        if augmentation_enabled:
            encoder_obs, encoder_future_obs, decoder_obs, decoder_future_obs = make_stage1_dual_views(
                obs, future_obs, config=augmentation_cfg
            )
        else:
            encoder_obs = decoder_obs = obs
            encoder_future_obs = decoder_future_obs = future_obs

        video_target_includes_current = False
        image_condition_prepared = False
        with torch.no_grad():
            if getattr(self, "wan_vfm", None) is not None:
                wan_features, _ = self.wan_vfm.encode_targets(encoder_obs, encoder_future_obs)
                if getattr(self, "_i2v_features_only", False):
                    video_target = None
                else:
                    joint_encode = getattr(self, "_prepare_video_target_and_image_condition", None)
                    if callable(joint_encode):
                        video_target = joint_encode(decoder_obs, decoder_future_obs)
                        image_condition_prepared = True
                    else:
                        _, video_target = self.wan_vae.encode_targets(decoder_obs, decoder_future_obs)
                video_target_includes_current = True
            elif hasattr(self.wan_vae, "encode_targets"):
                wan_features, video_target = self.wan_vae.encode_targets(decoder_obs, decoder_future_obs)
                video_target_includes_current = bool(getattr(self.wan_vae, "target_includes_current_frame", True))
            else:
                wan_features = self.wan_vae.encode_video_with_current(encoder_obs, encoder_future_obs)
                video_target = self.wan_vae.encode_future(decoder_future_obs)

            prepare_image_condition = getattr(self, "_prepare_video_image_condition", None)
            if prepare_image_condition is not None and video_target is not None and not image_condition_prepared:
                prepare_image_condition(decoder_obs)

            t_video_vae = int((wan_features if video_target is None else video_target).shape[2])
            video = torch.cat([encoder_obs.unsqueeze(1), encoder_future_obs], dim=1)
            t_full = int(video.shape[1])
            if t_full < t_video_vae:
                raise ValueError(f"cannot subsample vision VFM to {t_video_vae} frames from {t_full} input frames")
            if t_full == t_video_vae:
                sampled = video
            else:
                indices = torch.linspace(0, t_full - 1, t_video_vae, device=video.device).round().long()
                sampled = video.index_select(1, indices)
            sampled_obs = sampled[:, 0]
            sampled_future = sampled[:, 1:]
            if isinstance(self.raev2, nn.ModuleDict):
                rae_features = {
                    name: encoder(sampled_obs, sampled_future)
                    for name, encoder in self.raev2.items()
                }
            else:
                rae_features = self.raev2(sampled_obs, sampled_future)
        action_token_count = self._infer_action_token_count(batch)
        video_transition_count = t_video_vae - int(video_target_includes_current)
        return rae_features, wan_features, video_target, action_token_count, video_transition_count

    def _infer_action_token_count(self, batch: dict[str, Any]) -> int:
        actions = batch.get("actions")
        if actions is not None:
            return int(actions.shape[1])
        return int(self.cfg.action_horizon)

    def _expected_action_tokens_from_video_transitions(self, video_transition_count: int) -> int:
        video_stride = int(self.cfg.video_sample_stride)
        vae_stride = int(self.cfg.vae_temporal_downsample_factor)
        if video_stride <= 0 or vae_stride <= 0:
            raise ValueError("video_sample_stride and vae_temporal_downsample_factor must be positive")
        return int(video_transition_count) * video_stride * vae_stride

    def _teacher_latent(
        self, batch: dict[str, Any], detach: bool
    ) -> tuple[torch.Tensor, torch.Tensor | None, int, int]:
        rae_features, wan_features, video_target, action_token_count, video_transition_count = (
            self._extract_teacher_inputs(batch)
        )
        expected = self._expected_action_tokens_from_video_transitions(video_transition_count)
        if int(action_token_count) != expected:
            raise ValueError(f"Action/video time mismatch: action_token_count={action_token_count}, expected={expected}")
        if isinstance(rae_features, dict):
            feature_sources = dict(rae_features)
            if "wan2_2_vae" in self.compressor.feature_order:
                feature_sources["wan2_2_vae"] = wan_features
            z_teacher = self.compressor(
                rae_features=None,
                wan_vae_features=None,
                feature_sources=feature_sources,
                action_token_count=action_token_count,
                video_transition_count=video_transition_count,
            )
        else:
            z_teacher = self.compressor(
                rae_features=rae_features,
                wan_vae_features=wan_features,
                action_token_count=action_token_count,
                video_transition_count=video_transition_count,
            )
        if detach:
            z_teacher = z_teacher.detach()
        return z_teacher, (None if video_target is None else video_target.detach()), action_token_count, video_transition_count

    def _sample_flow_pair(self, target: torch.Tensor) -> FlowMatchingPair:
        return sample_wan_flow_matching_pair(
            target,
            shift=float(self.cfg.flow_train_shift),
            num_train_timesteps=int(self.cfg.flow_num_train_timesteps),
        )

    def _flow_weight(self, timestep: torch.Tensor) -> torch.Tensor:
        return wan_training_weight(
            timestep,
            shift=float(self.cfg.flow_train_shift),
            num_train_timesteps=int(self.cfg.flow_num_train_timesteps),
        )

    def _weighted_video_mse(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        timestep: torch.Tensor,
        video_is_pad: torch.Tensor | None = None,
    ) -> torch.Tensor:
        loss_token = F.mse_loss(pred.float(), target.float(), reduction="none").mean(dim=(1, 3, 4))
        if video_is_pad is None:
            per_sample = loss_token.mean(dim=1)
        else:
            if video_is_pad.shape != loss_token.shape:
                raise ValueError(f"video loss mask shape mismatch: mask={tuple(video_is_pad.shape)} loss={tuple(loss_token.shape)}")
            valid = (~video_is_pad).to(device=loss_token.device, dtype=loss_token.dtype)
            valid_sum = valid.sum(dim=1).clamp_min(1.0)
            pred = pred.masked_fill(video_is_pad[:, None, :, None, None], 0.0)
            target = target.masked_fill(video_is_pad[:, None, :, None, None], 0.0)
            loss_token = F.mse_loss(pred.float(), target.float(), reduction="none").mean(dim=(1, 3, 4))
            per_sample = (loss_token * valid).sum(dim=1) / valid_sum
        weight = self._flow_weight(timestep).to(device=per_sample.device, dtype=per_sample.dtype)
        return (per_sample * weight).mean()

    def _batch_image_is_pad(self, batch: dict[str, Any]) -> torch.Tensor | None:
        image_is_pad = batch.get("image_is_pad")
        if image_is_pad is None:
            return None
        if image_is_pad.ndim != 2:
            raise ValueError(f"`image_is_pad` must be [B,T], got {tuple(image_is_pad.shape)}")
        return image_is_pad.to(device=self.device, dtype=torch.bool)

    @staticmethod
    def _raise_if_nonfinite(value: torch.Tensor, name: str) -> None:
        if not torch.isfinite(value.detach()).all():
            raise FloatingPointError(f"{name} became non-finite")

    @staticmethod
    def _align_image_pad_to_video_loss(
        image_is_pad: torch.Tensor | None,
        *,
        loss_steps: int,
        include_initial_video_step: bool,
    ) -> torch.Tensor | None:
        if image_is_pad is None:
            return None
        if image_is_pad.shape[1] == loss_steps:
            return image_is_pad
        if image_is_pad.shape[1] < 1:
            raise ValueError("`image_is_pad` must contain at least one frame")
        tail_steps = int(loss_steps) - int(include_initial_video_step)
        if tail_steps <= 0:
            return image_is_pad[:, :loss_steps]
        tail = image_is_pad[:, 1:]
        if tail.shape[1] == tail_steps:
            tail_is_pad = tail
        else:
            if tail.shape[1] % tail_steps != 0:
                raise ValueError(
                    f"cannot align image padding mask to video latent time: "
                    f"num_future_frames={tail.shape[1]} loss_steps={loss_steps}"
                )
            temporal_factor = tail.shape[1] // tail_steps
            tail_is_pad = tail.view(tail.shape[0], tail_steps, temporal_factor).all(dim=2)
        if include_initial_video_step:
            return torch.cat([image_is_pad[:, :1], tail_is_pad], dim=1)
        return tail_is_pad

    def _sample_video_flow_pair(
        self, video_target: torch.Tensor, video_transition_count: int
    ) -> tuple[FlowMatchingPair, int]:
        current_count = int(video_target.shape[2]) - int(video_transition_count)
        if current_count < 0:
            raise ValueError(f"video_transition_count={video_transition_count} exceeds video time={video_target.shape[2]}")
        if current_count == 0:
            return self._sample_flow_pair(video_target), 0
        current = video_target[:, :, :current_count]
        future = video_target[:, :, current_count:]
        future_pair = self._sample_flow_pair(future)
        return (
            FlowMatchingPair(
                noisy=torch.cat([current, future_pair.noisy], dim=2),
                timestep=future_pair.timestep,
                target_velocity=torch.cat([torch.zeros_like(current), future_pair.target_velocity], dim=2),
                noise=torch.cat([torch.zeros_like(current), future_pair.noise], dim=2),
            ),
            current_count,
        )

    def _video_flow_loss(
        self,
        pred_video: torch.Tensor,
        target_velocity: torch.Tensor,
        timestep: torch.Tensor,
        current_count: int,
        image_is_pad: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if int(current_count) <= 0:
            video_is_pad = self._align_image_pad_to_video_loss(
                image_is_pad, loss_steps=int(pred_video.shape[2]), include_initial_video_step=True
            )
            return self._weighted_video_mse(pred_video, target_velocity, timestep, video_is_pad)
        pred = pred_video[:, :, current_count:]
        target = target_velocity[:, :, current_count:]
        video_is_pad = self._align_image_pad_to_video_loss(
            image_is_pad, loss_steps=int(pred.shape[2]), include_initial_video_step=False
        )
        return self._weighted_video_mse(pred, target, timestep, video_is_pad)

    def _build_mot_attention_mask(
        self,
        pre_states: dict[str, dict[str, Any]],
        seq_lens: dict[str, int],
        device: torch.device,
    ) -> torch.Tensor:
        if "video" not in seq_lens:
            return build_causal_expert_mask(seq_lens, order=self.expert_order).to(device=device)
        video_meta = pre_states["video"].get("meta", {})
        video_tokens_per_frame = int(video_meta.get("tokens_per_frame", 0))
        if video_tokens_per_frame <= 0:
            raise ValueError("video pre_dit metadata must contain positive `tokens_per_frame`")
        video_mask = self.video_expert.build_video_to_video_mask(
            video_seq_len=int(seq_lens["video"]),
            video_tokens_per_frame=video_tokens_per_frame,
            device=device,
        )
        return build_latent_video_action_training_mask(
            seq_lens,
            video_to_video_mask=video_mask,
            video_tokens_per_frame=video_tokens_per_frame,
            action_can_see_latent=self._action_can_see_latent(),
            order=self.expert_order,
        ).to(device=device)

    def _aligned_sequence_freqs(
        self,
        expert: nn.Module,
        seq_len: int,
        spatial_sentinel: float,
        device: torch.device,
        temporal_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        seq_len = int(seq_len)
        for name in ("rope_3d_f_base", "rope_3d_h_base", "rope_3d_w_base"):
            if not hasattr(expert, name):
                raise TypeError(f"expert {type(expert).__name__} lacks `{name}`")
        per_transition = int(self.cfg.video_sample_stride) * int(self.cfg.vae_temporal_downsample_factor)
        if per_transition <= 0 or seq_len % per_transition != 0:
            raise ValueError(f"sequence length {seq_len} must be divisible by {per_transition}")
        if temporal_positions is None:
            ids = torch.arange(seq_len, device=device, dtype=torch.float64)
            transition_ids = torch.div(ids, per_transition, rounding_mode="floor")
            substep_ids = torch.remainder(ids, per_transition)
            frame_positions = transition_ids + (substep_ids + 1.0) / float(per_transition + 1)
        else:
            frame_positions = torch.as_tensor(temporal_positions, device=device, dtype=torch.float64)
            if frame_positions.ndim not in (1, 2) or frame_positions.shape[-1] != seq_len:
                raise ValueError(f"temporal_positions must be [S] or [B,S], got {tuple(frame_positions.shape)}")
        spatial_positions = torch.full_like(frame_positions, float(spatial_sentinel))
        f_freqs = frame_positions.unsqueeze(-1) * expert.rope_3d_f_base.to(device=device)
        h_freqs = spatial_positions.unsqueeze(-1) * expert.rope_3d_h_base.to(device=device)
        w_freqs = spatial_positions.unsqueeze(-1) * expert.rope_3d_w_base.to(device=device)
        freqs = torch.cat([f_freqs, h_freqs, w_freqs], dim=-1).float()
        complex_freqs = torch.polar(torch.ones_like(freqs), freqs)
        if frame_positions.ndim == 1:
            return complex_freqs.view(seq_len, 1, -1)
        return complex_freqs.view(frame_positions.shape[0], seq_len, 1, -1)

    def _video_pre_dit(
        self,
        latents: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
    ) -> dict[str, Any]:
        weight = getattr(self.video_expert, "patch_embedding", None)
        compute_dtype = weight.weight.dtype if weight is not None else latents.dtype
        return self.video_expert.pre_dit(
            x=latents.to(dtype=compute_dtype),
            timestep=timestep.to(dtype=compute_dtype),
            context=context.to(dtype=compute_dtype),
            context_mask=context_mask,
            fuse_vae_embedding_in_latents=bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False)),
        )

    def _sequence_pre_dit(
        self,
        expert: nn.Module,
        tokens: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        spatial_sentinel: float | None = None,
        action_space_id: str | None = None,
        temporal_positions: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        if hasattr(expert, "action_encoder_for"):
            weight = expert.action_encoder_for(action_space_id)
        else:
            weight = getattr(expert, "action_encoder", None)
        compute_dtype = weight.weight.dtype if weight is not None else tokens.dtype
        pre = expert.pre_dit(
            action_tokens=tokens.to(dtype=compute_dtype),
            timestep=timestep.to(dtype=compute_dtype),
            context=context.to(dtype=compute_dtype),
            context_mask=context_mask,
            action_space_id=action_space_id,
        )
        if spatial_sentinel is not None:
            aligned = self._aligned_sequence_freqs(
                expert,
                seq_len=int(tokens.shape[1]),
                spatial_sentinel=float(spatial_sentinel),
                device=pre["tokens"].device,
                temporal_positions=temporal_positions,
            )
            pre["freqs"] = aligned.to(dtype=pre["freqs"].dtype)
            pre["meta"]["rope_mode"] = "aligned_3d"
            pre["meta"]["rope_spatial_sentinel"] = float(spatial_sentinel)
        return pre

    def _zero_timestep(self, tokens: torch.Tensor) -> torch.Tensor:
        return torch.zeros(tokens.shape[0], device=tokens.device, dtype=tokens.dtype)

    def _build_inference_schedule(
        self,
        num_inference_steps: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
        shift_override: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if int(num_inference_steps) <= 0:
            raise ValueError(f"num_inference_steps must be positive, got {num_inference_steps}")
        shift = float(self.cfg.flow_train_shift if shift_override is None else shift_override)
        steps = float(self.cfg.flow_num_train_timesteps)
        u = torch.linspace(1.0, 0.0, int(num_inference_steps) + 1, device=device, dtype=torch.float32)
        sigma = shift * u / (1.0 + (shift - 1.0) * u)
        timesteps = sigma[:-1] * steps
        deltas = sigma[1:] - sigma[:-1]
        return timesteps.to(dtype=dtype), deltas.to(dtype=dtype)

    @staticmethod
    def _flow_step(sample: torch.Tensor, velocity: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        delta = delta.to(device=sample.device, dtype=sample.dtype)
        if delta.ndim == 0:
            return sample + velocity * delta
        return sample + velocity * delta.view(-1, *([1] * (sample.ndim - 1)))

    def _decode_video_latents(self, latents: torch.Tensor):
        if not hasattr(self.wan_vae, "decode_latents"):
            raise NotImplementedError("Configured Wan VAE wrapper does not implement decode_latents.")
        return self.wan_vae.decode_latents(latents)

    def save_checkpoint(self, path: str | Path, optimizer=None, step: int | None = None) -> None:
        del optimizer
        from mobridge.checkpoint import build_checkpoint_payload
        payload = build_checkpoint_payload(self, step=0 if step is None else int(step))
        torch.save(payload, str(path))

    def load_checkpoint(self, path: str | Path, optimizer=None, strict: bool = True) -> int:
        del optimizer, strict
        from mobridge.checkpoint import load_weights
        return load_weights(self, path)


def _parse_torch_dtype(value: Any) -> torch.dtype:
    if isinstance(value, torch.dtype):
        return value
    key = str(value).lower()
    if key in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if key in {"fp16", "float16", "half"}:
        return torch.float16
    if key in {"fp32", "float32", "float"}:
        return torch.float32
    raise ValueError(f"unsupported torch dtype: {value!r}")


def _repo_abs(path: str | Path | None) -> str | None:
    if path in (None, ""):
        return None
    p = Path(path)
    if not p.is_absolute():
        p = Path(__file__).resolve().parents[3] / p
    return str(p)


def _fastwam_dit_configs(cfg: WorldLatentMoTConfig):
    init_cfg = dict(cfg.fastwam_initialization or {})
    defaults = default_fastwam_dit_configs(action_dim=int(cfg.action_dim), world_latent_dim=int(cfg.world_latent_dim))
    video_cfg = dict(init_cfg.get("video_dit_config", defaults["video_dit_config"]))
    action_cfg = dict(init_cfg.get("action_dit_config", defaults["action_dit_config"]))
    latent_cfg = dict(init_cfg.get("latent_dit_config", defaults["latent_dit_config"]))
    video_cfg["action_dim"] = int(cfg.action_dim)
    action_cfg["action_dim"] = int(cfg.action_dim)
    if bool(cfg.routed_action_io):
        action_space_ids = list(dict.fromkeys(str(value) for value in (cfg.action_space_ids or ())))
        if not action_space_ids:
            raise ValueError("routed_action_io=True requires at least one model.action_space_ids entry")
        action_cfg["action_space_ids"] = action_space_ids
    else:
        action_cfg.pop("action_space_ids", None)
    latent_cfg["action_dim"] = int(cfg.world_latent_dim)
    latent_cfg.pop("action_space_ids", None)
    return init_cfg, video_cfg, action_cfg, latent_cfg


def _build_fastwam_dit_mot(
    cfg: WorldLatentMoTConfig,
    *,
    load_action_expert: bool = True,
    selected_experts: tuple[str, ...] | None = None,
):
    del selected_experts
    init_cfg, video_cfg, action_cfg, latent_cfg = _fastwam_dit_configs(cfg)
    from mobridge.models.wan22.action_dit import ActionDiT
    from mobridge.models.wan22.mot import MoT

    device = str(init_cfg.get("device", "cuda"))
    torch_dtype = _parse_torch_dtype(init_cfg.get("torch_dtype", "bf16"))
    model_id = init_cfg.get("model_id", "weights/Wan2.1-I2V-14B-480P")
    tokenizer_model_id = init_cfg.get("tokenizer_model_id", model_id)
    redirect_common_files = bool(init_cfg.get("redirect_common_files", False))
    skip_dit_load_from_pretrain = bool(init_cfg.get("skip_dit_load_from_pretrain", False))

    video = load_wan22_video_expert(
        video_dit_config=video_cfg,
        device=device,
        torch_dtype=torch_dtype,
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        redirect_common_files=redirect_common_files,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
    )
    action = None
    if load_action_expert:
        action = ActionDiT.from_pretrained(
            action_dit_config=action_cfg,
            action_dit_pretrained_path=_repo_abs(init_cfg.get("action_payload")),
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            device=device,
            torch_dtype=torch_dtype,
        )
    latent = ActionDiT.from_pretrained(
        action_dit_config=latent_cfg,
        action_dit_pretrained_path=_repo_abs(init_cfg.get("latent_payload")),
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        device=device,
        torch_dtype=torch_dtype,
    )
    experts = {"latent": latent, "video": video}
    if action is not None:
        experts["action"] = action
    for name, expert in experts.items():
        if int(expert.num_heads) != int(video.num_heads):
            raise ValueError(f"{name} num_heads={expert.num_heads} must match video num_heads={video.num_heads}")
        if int(expert.attn_head_dim) != int(video.attn_head_dim):
            raise ValueError(f"{name} attn_head_dim={expert.attn_head_dim} must match video attn_head_dim={video.attn_head_dim}")
        if int(len(expert.blocks)) != int(len(video.blocks)):
            raise ValueError(f"{name} num_layers={len(expert.blocks)} must match video num_layers={len(video.blocks)}")
    mot = MoT(
        mixtures=experts,
        mot_checkpoint_mixed_attn=bool(init_cfg.get("mot_checkpoint_mixed_attn", True)),
    )
    return latent, video, action, mot


class Stage1Model(WorldLatentMoTBase):
    """Base trainable-module policy for the MoBridge MoT model."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.configure_trainable()

    def configure_trainable(self) -> None:
        self.train()
        self.requires_grad_(False)
        _freeze(self.raev2)
        _freeze(self.wan_vae)
        self.train_compressor = True
        _set_trainable(self.compressor, True)
        _set_trainable(self.mot, True)
        _set_trainable(self.video_expert, True)
        if self.action_expert is not None:
            _set_trainable(self.action_expert, True)
        if self.latent_expert is not None:
            _set_trainable(self.latent_expert, True)
        if self.proprio_encoder is not None:
            _set_trainable(self.proprio_encoder, True)


def _canonical_vfm_name(name: str) -> str:
    normalized = str(name).strip().lower()
    return {
        "dino-video": "dino_video",
        "dinovideo": "dino_video",
        "vjepa2.1": "vjepa2_1",
        "vjepa21": "vjepa2_1",
        "vjepa2": "vjepa2_1",
        "wan2.2vae": "wan2_2_vae",
        "wan2.2_vae": "wan2_2_vae",
        "wan_vae": "wan2_2_vae",
    }.get(normalized, normalized)


def _enabled_vfm_names(vfm_cfg: dict[str, Any]) -> list[str]:
    configured = vfm_cfg.get("enabled", vfm_cfg.get("enabled_vfms"))
    if configured is None:
        configured = ["dino_video", "vjepa2_1", "wan2_2_vae"]
    elif isinstance(configured, str):
        configured = [configured]
    enabled = [_canonical_vfm_name(name) for name in configured]
    supported = {"dino_video", "vjepa2_1", "wan2_2_vae"}
    unknown = [name for name in enabled if name not in supported]
    if unknown:
        raise ValueError(f"Unsupported vfms.enabled entries {unknown}; expected {sorted(supported)}")
    if not enabled or len(set(enabled)) != len(enabled):
        raise ValueError(f"vfms.enabled must be a non-empty list without duplicates: {enabled}")
    return enabled


def _build_vfms(vfm_cfg: dict[str, Any]) -> tuple[nn.ModuleDict, nn.Module, list[str]]:
    vfm_cfg = dict(vfm_cfg or {})
    enabled = _enabled_vfm_names(vfm_cfg)
    vision_modules: dict[str, nn.Module] = {}
    for name in enabled:
        if name == "wan2_2_vae":
            continue
        vision_kwargs = dict(vfm_cfg.get(name, {}))
        if name == "dino_video":
            vision_modules[name] = DinoVideoWrapper(**vision_kwargs)
        else:
            vision_modules[name] = VJEPA21Wrapper(**vision_kwargs)
    wan_kwargs = dict(vfm_cfg.get("wan2_2_vae", vfm_cfg.get("wan_vae", {})))
    return nn.ModuleDict(vision_modules), Wan22VAEWrapper(**wan_kwargs), enabled


def build_mobridge_model(cfg: WorldLatentMoTConfig) -> Stage1Model:
    """Construct the MoBridge model for Stage 1 (13f 256p) or Stage 2 (61f 480p)."""
    groups = cfg.disentangled_stage1 or {}
    long_cfg = groups.get("long_sequence") or {}
    is_stage1 = not long_cfg.get("enabled", False) and int(cfg.action_horizon) == 12
    is_stage2 = (
        bool(long_cfg.get("enabled", False))
        and long_cfg.get("highres_spatial_protocol") == "dualview_832x480_v1"
        and int(cfg.action_horizon) == 60
    )
    if (
        not groups.get("enabled")
        or not (cfg.wan21_i2v or {}).get("enabled")
        or not groups.get("shared_tcp_mano_fm", {}).get("enabled")
        or not (is_stage1 or is_stage2)
    ):
        raise ValueError(
            "Expected MoBridge Stage 1 (13-frame 320x256, action_horizon=12) "
            "or Stage 2 (61-frame 832x480, action_horizon=60) configuration."
        )
    from .disentangled_stage1 import build_disentangled_stage1
    return build_disentangled_stage1(cfg)
