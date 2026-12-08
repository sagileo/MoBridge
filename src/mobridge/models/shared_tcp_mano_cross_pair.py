"""Cross-pair FM with layer-local reuse of the self target R stream.

This auxiliary objective does not invent a target-hand pose trajectory. Human
cross rows use the TCP input branch only (MANO, including its projection bias,
is omitted); target MANO state/beta still enters through the original proprio
condition. Robot rows additionally use their relative-opening pseudo target.
The opt-in hybrid protocol additionally consumes checked, CPU-retargeted MANO
labels and uses the same full80 action state as self reconstruction. Neither
protocol re-encodes the target first frame or generates a cross future video.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

import torch

from mobridge.core.flow_matching import FlowMatchingPair, masked_action_flow_loss
from mobridge.core.shared_tcp_mano import (
    GRIP_DIMS, action_structure_mask, human_rows, sanitize_action_pair,
)
from .physical_time import model_time_kwargs
from .long_sequence import encode_chunked_teacher, highres_dualview, mot_mask_kwargs
from .reference_text import context_payload, empty_reference_enabled
from .wan22.wan_video_dit import sinusoidal_embedding_1d


PROTOCOL = "shared_tcp_mano_reference_cross_v1"
HYBRID_PROTOCOL = "shared_tcp_mano_hybrid_reference_cross_v1"


def validate_reference_cross_config(cfg):
    """Fail before expensive model allocation for unsupported reuse recipes."""
    groups = cfg.disentangled_stage1 or {}
    options = dict(groups.get("reference_cross_pair") or {})
    if not options.get("enabled", False):
        return None
    if options.get("protocol") not in (PROTOCOL, HYBRID_PROTOCOL):
        raise ValueError(f"Reference cross-pair requires {PROTOCOL} or {HYBRID_PROTOCOL}")
    if float(cfg.stage1_text_dropout_prob) != 1. and not empty_reference_enabled(cfg):
        raise ValueError("Exact reference cross-pair reuse requires all-empty text (dropout=1) or empty reference policy")
    if not (getattr(cfg, "wan21_i2v", None) or {}).get("enabled", False):
        raise ValueError("Reference cross-pair requires native Wan I2V")
    if not groups.get("wan_native_preservation", {}).get("enabled", False):
        raise ValueError("Reference cross-pair requires native Wan zero-state conditioning")
    if not groups.get("shared_tcp_mano_fm", {}).get("enabled", False):
        raise ValueError("Reference cross-pair is specific to shared TCP/MANO FM")
    if groups.get("cross_pair", {}).get("train_enabled", False):
        raise ValueError("Legacy cross-pair and reference-reuse cross-pair cannot both run")
    if any(groups.get(key, {}).get("enabled", False) for key in ("short_history", "ucm_camera")):
        raise ValueError("Reference cross-pair does not support history or camera-only overrides")
    if int(groups.get("sink_tokens", 0)):
        raise ValueError("Reference cross-pair expects motion/camera without sink")
    if float((getattr(cfg, "video_lora", None) or {}).get("dropout", 0.)) != 0.:
        raise ValueError("Exact reference reuse requires zero VideoDiT LoRA dropout")
    fraction, weight = float(options.get("pair_fraction", .25)), float(options.get("action_weight", .25))
    if not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("reference_cross_pair.pair_fraction must be in (0,1]")
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError("reference_cross_pair.action_weight must be positive; disable with enabled=false")
    if options["protocol"] == HYBRID_PROTOCOL:
        from mobridge.core.shared_tcp_mano_mcp import TCP_FRAME_PROTOCOL
        if groups["shared_tcp_mano_fm"].get("tcp_frame_protocol") != TCP_FRAME_PROTOCOL:
            raise ValueError("Hybrid reference cross-pair requires the weighted MCP TCP frame protocol")
        mano_weight = float(options.get("mano_weight", .25))
        if not math.isfinite(mano_weight) or mano_weight <= 0:
            raise ValueError("reference_cross_pair.mano_weight must be positive and finite")
    return options


def _compact_payload(model, batch, options):
    cross = batch.get("cross_pair")
    if not isinstance(cross, Mapping):
        raise ValueError("Reference cross-pair requires its compact collator payload")
    contract = options.get("data_contract") or {}
    if not contract.get("fingerprint") or cross.get("protocol_fingerprint") != contract["fingerprint"]:
        raise ValueError("Reference cross-pair batch label/calibration contract mismatch")
    if options["protocol"] == HYBRID_PROTOCOL and contract.get("protocol") != HYBRID_PROTOCOL:
        raise ValueError("Hybrid reference cross-pair requires checked hybrid retargeting labels")
    count = len(batch["context"])
    src = torch.as_tensor(cross["source_indices"], dtype=torch.long, device=model.device)
    dst = torch.as_tensor(cross["target_indices"], dtype=torch.long, device=model.device)
    if (src.ndim != 1 or dst.shape != src.shape or not len(src)
            or bool(((src < 0) | (src >= count) | (dst < 0) | (dst >= count)).any())):
        raise ValueError("Reference cross-pair indices must index the current self microbatch")
    if len(src) != max(1, math.floor(count * float(options.get("pair_fraction", .25)))):
        raise ValueError("Reference cross-pair sample count differs from its configured fixed budget")
    targets = tuple(model._sources(batch, count)[i] for i in dst.detach().cpu().tolist())
    if list(targets) != list(cross["target_sources"]):
        raise ValueError("Reference cross-pair target embodiment/index mismatch")
    selected = torch.as_tensor(cross["selected"], dtype=torch.bool, device=model.device)
    if selected.shape != src.shape:
        raise ValueError("Reference cross-pair requires one validity flag per sampled row")
    actions, valid = model._targets(dict(cross, source=list(targets)), "actions", 80)
    if actions.shape != (len(src), model.horizon, 80):
        raise ValueError("Reference cross-pair action sequence shape mismatch")
    if options["protocol"] != HYBRID_PROTOCOL and bool(valid[..., 20:].any()):
        raise ValueError("Reference cross-pair must not supervise a fabricated MANO target")
    # Invalid rows stay in the denominator. Selection must not become a second
    # normalization over only the favorable/available directions.
    valid = valid & selected[:, None, None]
    confidence = model._action_confidence_weights(dict(cross, source=list(targets)), valid)
    return cross, src, dst, targets, actions.detach(), valid, confidence


def partial_action_pair(model, actions, sources):
    """A genuine 18/20D FM target, with no invented/noised MANO endpoint."""
    pair = model._sample_flow_pair(actions[..., :20])
    human = human_rows(sources, device=actions.device)
    structure = torch.ones(len(sources), 1, 20, dtype=torch.bool, device=actions.device)
    structure[:, :, GRIP_DIMS] = ~human[:, None, None]
    return FlowMatchingPair(
        noisy=pair.noisy.masked_fill(~structure, 0), timestep=pair.timestep,
        target_velocity=pair.target_velocity.masked_fill(~structure, 0),
        noise=pair.noise.masked_fill(~structure, 0))


def partial_action_pre_state(model, pair, context, context_mask, sources, *, frame_times_sec=None):
    """Same TCP/robot input projection, time convention and state/text pathway.

The human pose encoder is deliberately absent, not evaluated on a fictitious
mean pose. This is a partial-motion auxiliary decoder; the self path retains
the original joint TCP+MANO state and all its parameters/gradients.
"""
    return _action_pre_state(model, pair, context, context_mask, sources,
                             frame_times_sec=frame_times_sec, full_action=False)


def full_action_pair(model, actions, sources):
    """Hybrid cross has a checked full80 endpoint, with self structural masks."""
    return sanitize_action_pair(model._sample_flow_pair(actions), sources)


def full_action_pre_state(model, pair, context, context_mask, sources, *, frame_times_sec=None):
    return _action_pre_state(model, pair, context, context_mask, sources,
                             frame_times_sec=frame_times_sec, full_action=True)


def _action_pre_state(model, pair, context, context_mask, sources, *, frame_times_sec, full_action):
    expert, io = model.action_expert, model.action_expert.shared_tcp_mano_io
    action = pair.noisy.to(io.tcp_encoder.weight.dtype)
    if full_action:
        # All three projections execute for every rank, including all-rejected
        # and single-embodiment microbatches. No extra learnable parameters.
        tokens = io.encode(action, sources)
    else:
        human = human_rows(sources, device=action.device).to(action.dtype)[:, None, None]
        tokens = io.tcp_encoder(action.index_select(-1, io.tcp_indices))
        tokens = tokens + (1-human) * io.robot_grip_encoder(action.index_select(-1, io.grip_indices))
    tokens = tokens + expert.group_embedding.weight[0]
    fp32_time = model.shared_tcp_mano_options.get("sequence_timestep_precision") == "fp32"
    timestep = pair.timestep.float() if fp32_time else pair.timestep.to(tokens.dtype)
    features = sinusoidal_embedding_1d(expert.freq_dim, timestep).to(expert.time_embedding[0].weight.dtype)
    modulation = expert.time_projection(expert.time_embedding(features)).unflatten(1, (6, expert.hidden_dim))
    steps = torch.arange(1, model.horizon+1, device=action.device)
    return dict(tokens=tokens,
        freqs=model._freqs(expert, steps, -1., action.device, frame_times_sec=frame_times_sec),
        t_mod=modulation[:, None].expand(-1, model.horizon, -1, -1),
        context=expert.text_embedding(context.to(tokens.dtype)),
        context_mask=context_mask[:, None].expand(-1, model.horizon, -1))


def motion_pre_state(model, latent, context, context_mask, *, frame_times_sec=None):
    """Only motion queries are computed; camera cannot reach action."""
    motion = latent[:, model.group_slices["motion"]]
    if motion.shape[1] != model.horizon:
        raise ValueError("Reference cross-pair requires one motion slot per action time")
    expert = model.latent_expert
    state = model._sequence_pre_dit(expert, motion, model._zero_timestep(motion), context, context_mask)
    state["tokens"] = state["tokens"] + expert.group_embedding.weight[0]
    steps = torch.arange(1, model.horizon+1, device=motion.device)
    state["freqs"] = model._freqs(expert, steps, -2., motion.device, frame_times_sec=frame_times_sec)
    return state


def cross_attention_mask(count, horizon, reference_tokens, *, device, latent_tokens=None):
    """Q=[motion,action], KV=[motion,R_B,action]; no generated-video keys."""
    nl = horizon if latent_tokens is None else int(latent_tokens)
    mask = torch.ones(count, nl+horizon, nl+horizon+reference_tokens, device=device, dtype=torch.bool)
    mask[:, :nl, nl+reference_tokens:] = False
    return mask


def hybrid_action_loss(prediction, pair, valid, confidence, sources, flow_weight, options):
    """Each group averages valid elements per row, then all K sampled rows.

    Failed fitting/projection rows must not be removed from K. Confidence is
    an error weight, not a denominator, consistently with self reconstruction.
    """
    valid = valid & action_structure_mask(sources, device=prediction.device)[:, None]
    values = {}
    for name, columns in (("action", slice(0, 20)), ("mano", slice(20, 80))):
        values[name] = masked_action_flow_loss(prediction[..., columns], pair.target_velocity[..., columns],
            valid[..., columns], flow_weight,
            confidence=None if confidence is None else confidence[..., columns])
    total = (float(options.get("action_weight", .25)) * values["action"]
             + float(options.get("mano_weight", .25)) * values["mano"])
    return total, {f"cross_pair/loss_{key}": value.detach() for key, value in values.items()}


def run_reference_cross_training(model, states, context, context_mask, batch, latent):
    options = validate_reference_cross_config(model.cfg)
    if not options or not model.training:
        return model._run_mot(states, context, context_mask), {}
    if not getattr(model, "native_i2v", False):
        raise ValueError("Reference reuse requires native Wan2.1 I2V conditioning")
    slot = batch.get("external_motion_cross_slot")
    external = slot is not None
    if external:
        if (not highres_dualview(model) or options["protocol"] != HYBRID_PROTOCOL
                or len(latent) != 1 or type(slot) is not int or slot not in range(4)):
            raise ValueError("External motion requires a singleton high-res hybrid batch with microstep slot 0..3")
        active = slot in (1, 3)
        if ("cross_pair" in batch) != active or ("motion_donor" in batch) != active:
            raise ValueError("External motion donor and B→A labels must appear together on slots 1 and 3 only")
        if not active:
            zero = latent.new_zeros(())
            return model._run_mot(states, context, context_mask), {
                "loss": zero, "cross_pair/sample_fraction": zero, "cross_pair/valid_fraction": zero,
                "cross_pair/loss_action": zero, "cross_pair/loss_mano": zero}
    elif highres_dualview(model) and len(latent) == 1:
        raise ValueError("Singleton high-res hybrid training cannot pair A with itself; missing donor schedule")
    cross, src, dst, sources, actions, valid, confidence = _compact_payload(model, batch, options)
    # Use exactly the self B context: identical empty T5, B proprio/body and
    # padding. No extra text/proprio encoding or detached context cache.
    if empty_reference_enabled(model.cfg):
        reference = states["video"].get("reference_sequence_context")
        if reference is None or "context_segments" not in states["video"]:
            raise ValueError("Captioned self cross-pair requires explicit always-empty R contexts")
        target_context = reference[0].index_select(0, dst)
        target_mask = reference[1].index_select(0, dst)
    else:
        target_context = context.index_select(0, dst)
        target_mask = context_mask.index_select(0, dst)
    if external:
        # All indices are singleton-local: dst[0] is A in the self K/V; the
        # source and its clock are B, NOT latent[src] or the clock of A.
        donor = batch["motion_donor"]
        if list(model._sources(donor, 1)) != list(cross["source_sources"]):
            raise ValueError("Cross labels and donor video disagree about B's embodiment")
        times = torch.as_tensor(donor["frame_times_sec"])
        if not torch.equal(times, torch.as_tensor(cross["frame_times_sec"]).to(times)):
            raise ValueError("Cross labels and donor video must use B's source clock")
        motion, _, _, _ = encode_chunked_teacher(model, donor, detach=False, mode="dual",
                                                donor_motion_only=True)
    else:
        times = batch["frame_times_sec"].index_select(0, src.to(batch["frame_times_sec"].device))
        motion = latent.index_select(0, src)
    clock = model_time_kwargs(model, frame_times_sec=times, batch_size=len(src), external_latent=True)
    hybrid = options["protocol"] == HYBRID_PROTOCOL
    pair = (full_action_pair if hybrid else partial_action_pair)(model, actions, sources)
    cross_states = dict(
        latent=motion_pre_state(model, motion, target_context, target_mask, **clock),
        action=(full_action_pre_state if hybrid else partial_action_pre_state)(
            model, pair, target_context, target_mask, sources, **clock))
    nr = int(states["video"]["meta"]["reference_token_count"])
    payload = dict(
        embeds_all={name: state["tokens"] for name, state in cross_states.items()},
        freqs_all={name: state["freqs"] for name, state in cross_states.items()},
        t_mod_all={name: state["t_mod"] for name, state in cross_states.items()},
        context_all={name: context_payload(state) for name, state in cross_states.items()},
        target_indices=dst,
        attention_mask=cross_attention_mask(len(src), model.horizon, nr, device=latent.device,
            latent_tokens=cross_states["latent"]["tokens"].shape[1]))
    lengths = {name: state["tokens"].shape[1] for name, state in states.items()}
    result = model.mot(
        embeds_all={name: state["tokens"] for name, state in states.items()},
        **mot_mask_kwargs(model, states, lengths, context.device),
        freqs_all={name: state["freqs"] for name, state in states.items()},
        t_mod_all={name: state["t_mod"] for name, state in states.items()},
        context_all={name: context_payload(state) for name, state in states.items()},
        video_latent_attention_mask=model._video_latent_ca_mask(states),
        cross_reference=payload)
    prediction = model.action_expert.shared_tcp_mano_io.decode(result.pop("cross_action"), sources)
    result.pop("cross_latent")
    if hybrid:
        weight = model._flow_weight(pair.timestep)
        loss, metrics = hybrid_action_loss(prediction, pair, valid, confidence, sources, weight, options)
        if external:
            # The trainer averages four microsteps. Two carry one cross row:
            # (0 + 2*L1 + 0 + 2*L3)/4 = (L1 + L3)/2, including rejected rows.
            loss = 2 * loss
        usable = valid & (confidence > 0) if external and confidence is not None else valid
        diagnostic = cross.get("hybrid_diagnostics", {})
        # Label generation happens in CPU loader workers. Report compact
        # timing/acceptance statistics without logging per-hand records each
        # step; these are diagnostics, never extra training losses.
        for key in ("label_seconds", "opening_solver_seconds", "attempted_hands",
                    "passed_hands", "rejected_hands"):
            metrics[f"cross_labels/{key}"] = loss.new_tensor(float(diagnostic.get(key, 0)))
        return result, dict(loss=loss, **metrics,
            **{"cross_pair/sample_fraction": loss.new_tensor(len(src)/len(latent)),
               "cross_pair/valid_fraction": usable.flatten(1).any(1).float().mean().detach()})
    loss = masked_action_flow_loss(prediction[..., :20], pair.target_velocity, valid[..., :20],
        model._flow_weight(pair.timestep), confidence=None if confidence is None else confidence[..., :20])
    return result, dict(loss=float(options.get("action_weight", .25))*loss,
        **{"cross_pair/loss_action": loss.detach(),
           "cross_pair/sample_fraction": loss.new_tensor(len(src)/len(latent)),
           "cross_pair/valid_fraction": valid[..., :20].flatten(1).any(1).float().mean().detach()})
