"""Opt-in shared TCP plus MANO PCA FM, with no additional denoising pass."""
from __future__ import annotations

from collections.abc import Mapping
import math

import torch
from torch import nn

from mobridge.core.shared_tcp_mano import (
    ACTION_DIM, PROPRIO_DIM, PROTOCOL, TCP_DIMS, GRIP_DIMS, HAND_SLICE,
    action_structure_mask, human_rows, sanitize_action, sanitize_action_pair,
)
from mobridge.core.flow_matching import masked_action_flow_loss
from .wan21_disentangled import Wan21I2VDisentangledStage1Model


def validate_shared_tcp_mano_config(cfg):
    options = dict((cfg.disentangled_stage1 or {}).get("shared_tcp_mano_fm") or {})
    if not options.get("enabled", False) or options.get("protocol") != PROTOCOL:
        raise ValueError(f"Shared TCP/MANO FM requires explicit {PROTOCOL}")
    from mobridge.core.shared_tcp_mano_mcp import LEGACY_TCP_FRAME_PROTOCOL, TCP_FRAME_PROTOCOL
    if options.get("tcp_frame_protocol", LEGACY_TCP_FRAME_PROTOCOL) not in (
            LEGACY_TCP_FRAME_PROTOCOL, TCP_FRAME_PROTOCOL):
        raise ValueError("Unknown shared TCP/MANO TCP frame protocol")
    tcp_labels = options.get("tcp_label_protocol")
    if (tcp_labels not in (None, "fitted_mano_tcp_v1")
            or (tcp_labels is not None and options.get("tcp_frame_protocol") != TCP_FRAME_PROTOCOL)):
        raise ValueError("Fitted-MANO TCP labels require their explicit mixed-MCP protocol")
    if options.get("temporal_sampling") not in (None, "shared_tcp_mano_source_rate13_v1",
                                               "shared_tcp_mano_source_rate61_v1"):
        raise ValueError("Unknown TCP/MANO temporal sampling protocol")
    if options.get("sequence_timestep_precision", "legacy") not in ("legacy", "fp32"):
        raise ValueError("sequence_timestep_precision must be legacy or fp32")
    if (cfg.action_dim, cfg.proprio_dim) != (ACTION_DIM, PROPRIO_DIM):
        raise ValueError("Shared TCP/MANO FM requires action80 and proprio102")
    cross = (cfg.disentangled_stage1 or {}).get("cross_pair") or {}
    if cross.get("train_enabled", True) or int(cross.get("eval_pairs_per_direction", 0)):
        raise ValueError("Shared TCP/MANO FM is self-only; cross training/evaluation must be disabled")
    from .shared_tcp_mano_cross_pair import validate_reference_cross_config
    validate_reference_cross_config(cfg)
    if (cfg.disentangled_stage1 or {}).get("shared_tcp_hand_fm", {}).get("enabled", False):
        raise ValueError("Keypoint FM and MANO FM are separate protocols and cannot both be enabled")
    weight = float(options.get("mano_loss_weight", options.get("hand_loss_weight", 1.)))
    if "mano_loss_weight" in options and "hand_loss_weight" in options and float(options["hand_loss_weight"]) != weight:
        raise ValueError("Conflicting MANO loss weight options")
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("mano_loss_weight must be finite and nonnegative")
    if (cfg.disentangled_stage1 or {}).get("allow_shared_human_weights_migration", False):
        raise ValueError("Legacy shared-human checkpoints cannot initialize shared TCP/MANO FM")
    return options


class SharedTCPManoActionIO(nn.Module):
    """One shared18D pose interface plus robot2D and human60D fixed graph."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.tcp_encoder = nn.Linear(18, hidden_dim)
        self.robot_grip_encoder = nn.Linear(2, hidden_dim)
        self.mano_encoder = nn.Linear(60, hidden_dim)
        self.tcp_decoder = nn.Linear(hidden_dim, 18)
        self.robot_grip_decoder = nn.Linear(hidden_dim, 2)
        self.mano_decoder = nn.Linear(hidden_dim, 60)
        self.register_buffer("tcp_indices", torch.tensor(TCP_DIMS), persistent=False)
        self.register_buffer("grip_indices", torch.tensor(GRIP_DIMS), persistent=False)

    def encode(self, action, sources):
        value = sanitize_action(action, sources).to(self.tcp_encoder.weight.dtype)
        human = human_rows(sources, device=value.device).to(value.dtype)[:, None, None]
        tcp = self.tcp_encoder(value.index_select(-1, self.tcp_indices))
        grip = self.robot_grip_encoder(value.index_select(-1, self.grip_indices))
        mano = self.mano_encoder(value[..., HAND_SLICE])
        return tcp + (1 - human) * grip + human * mano

    def decode(self, hidden, sources):
        value = hidden.to(self.tcp_decoder.weight.dtype)
        human = human_rows(sources, device=value.device).to(value.dtype)[:, None, None]
        tcp = self.tcp_decoder(value)
        grip = self.robot_grip_decoder(value) * (1 - human)
        mano = self.mano_decoder(value) * human
        return torch.cat((tcp[..., :9], grip[..., :1], tcp[..., 9:], grip[..., 1:], mano), -1)


def grouped_action_flow_loss(prediction, pair, valid, confidence, sources, weight,
                             *, mano_loss_weight=1.):
    """TCP and pose groups each normalize per sample, then full microbatch.

    Confidence multiplies errors only: dividing by confidence sum would undo
    the intentional downweighting of unreliable hand-fit supervision.
    """
    structure = action_structure_mask(sources, device=prediction.device)[:, None]
    valid = valid.to(device=prediction.device, dtype=torch.bool) & structure
    losses = {}
    for name, columns in (("tcp", slice(0, 20)), ("mano", HAND_SLICE)):
        losses[name] = masked_action_flow_loss(prediction[..., columns], pair.target_velocity[..., columns],
            valid[..., columns], weight, confidence=None if confidence is None else confidence[..., columns])
    loss = losses["tcp"] + float(mano_loss_weight) * losses["mano"]
    humans = human_rows(sources, device=prediction.device).sum()
    mano_sum = (losses["mano"] * len(sources)).detach()
    return loss, dict(loss_tcp=losses["tcp"].detach(), loss_mano=losses["mano"].detach(),
        loss_mano_human_mean=mano_sum / humans.clamp_min(1),
        # Reduce these sufficient statistics together with ordinary metrics;
        # averaging per-rank human means biases mixed-source diagnostics.
        _mano_loss_sum=mano_sum, _mano_sample_count=humans.detach())


class SharedTCPManoFMStage1Model(Wan21I2VDisentangledStage1Model):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.shared_tcp_mano_options = validate_shared_tcp_mano_config(self.cfg)
        probe = next(self.action_expert.parameters())
        del self.action_expert.action_encoders
        del self.action_expert.action_decoders
        self.action_expert.shared_tcp_mano_io = SharedTCPManoActionIO(self.action_expert.hidden_dim).to(
            device=probe.device, dtype=probe.dtype)
        self.action_expert.action_dim = ACTION_DIM
        self.proprio_encoder = nn.Linear(PROPRIO_DIM, self.cfg.text_dim).to(device=probe.device, dtype=probe.dtype)

    def _encode_proprio(self, proprio, sources):
        if proprio.shape != (len(sources), 1, PROPRIO_DIM):
            raise ValueError("Shared TCP/MANO proprio must be [B,1,102]")
        human = human_rows(sources, device=proprio.device)
        structure = torch.ones(len(sources), 1, PROPRIO_DIM, dtype=torch.bool, device=proprio.device)
        structure[:, :, 20:] = human[:, None, None]
        for side in range(2):
            valid = human[:, None] & (proprio[..., 100 + side] > .5)
            structure[..., 20 + 30 * side:50 + 30 * side] &= valid[..., None]
            structure[..., 80 + 10 * side:90 + 10 * side] &= valid[..., None]
        value = proprio.masked_fill(~structure, 0).to(self.proprio_encoder.weight.dtype)
        return self.proprio_encoder(value)

    def _encode_action(self, action, sources):
        return self.action_expert.shared_tcp_mano_io.encode(action, sources)

    def _decode_action_camera(self, tokens, sources):
        return (self.action_expert.shared_tcp_mano_io.decode(tokens[:, :self.horizon], sources),
                self.action_expert.camera_decoder(tokens[:, self.horizon:]))

    def _sanitize_action_state(self, action, sources):
        return sanitize_action(action, sources)

    def _targets(self, batch, key, width):
        target, valid = super()._targets(batch, key, width)
        if key == "actions":
            sources = self._sources(batch, len(target))
            valid &= action_structure_mask(sources, device=valid.device)[:, None]
            target = sanitize_action(target, sources)
        return target, valid

    def _sample_action_flow_pair(self, actions, batch):
        return sanitize_action_pair(self._sample_flow_pair(actions), self._sources(batch, len(actions)))

    def _action_confidence_weights(self, batch, valid):
        # TCP retains the existing raw-confidence mapping. MANO confidence is
        # already mean21(map(point_confidence) * point_valid) in the cache;
        # applying the saturation map again would inflate its supervision.
        mapped = super()._action_confidence_weights(batch, valid)
        if mapped is None:
            return None
        pose = batch["action_confidence"].to(device=valid.device, dtype=torch.float32)[..., HAND_SLICE]
        pose = pose.masked_fill(~valid[..., HAND_SLICE], 0)
        return torch.cat((mapped[..., :20], pose), -1)

    def _action_reconstruction_loss(self, pred, pair, valid, confidence, batch):
        return grouped_action_flow_loss(pred, pair, valid, confidence,
            self._sources(batch, len(pred)), self._flow_weight(pair.timestep),
            mano_loss_weight=float(self.shared_tcp_mano_options.get("mano_loss_weight",
                self.shared_tcp_mano_options.get("hand_loss_weight", 1.))))

    def _run_training_mot(self, states, context, context_mask, *, batch, latent):
        options = (self.cfg.disentangled_stage1 or {}).get("reference_cross_pair") or {}
        if not self.training or not options.get("enabled", False):
            return super()._run_training_mot(states, context, context_mask, batch=batch, latent=latent)
        from .shared_tcp_mano_cross_pair import run_reference_cross_training
        return run_reference_cross_training(self, states, context, context_mask, batch, latent)

    def infer_cross_pair_batch(self, *args, **kwargs):
        raise ValueError("Shared TCP/MANO FM does not implement cross-pair supervision or evaluation")

    def load_checkpoint(self, path, optimizer=None, strict=True):
        del optimizer, strict
        from mobridge.checkpoint import load_weights
        return load_weights(self, path)
