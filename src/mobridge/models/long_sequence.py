"""Opt-in chunk-local teacher encoding and joint native-I2V generation.

No parameters live here. Q-Former memory/queries keep the original 13-frame
protocol; only their outputs enter the globally timed MoT sequence.
"""
from __future__ import annotations

from contextlib import contextmanager
import numpy as np
import torch

PROTOCOL = "chunk13_joint61_v1"
HIGHRES_PROTOCOL = "dualview_832x480_v1"
ENCODER_HW = (256, 320)
DECODER_HW = (480, 832)


def highres_dualview(model):
    return (getattr(model, "long_sequence_options", None) or {}).get(
        "highres_spatial_protocol") == HIGHRES_PROTOCOL


def inference_decoder_obs(model, batch, override=None):
    """An explicit transfer target wins. Never silently upscale the source view."""
    if not highres_dualview(model):
        return batch["obs"] if override is None else override
    image = batch.get("decoder_obs") if override is None else override
    if image is None or image.ndim != 4 or tuple(image.shape[1:]) != (3, *DECODER_HW):
        raise ValueError("High-resolution inference requires target decoder_obs [B,3,480,832]")
    return image


def decoder_pixels(rgb, device):
    """Same normalization as the loader; eval may supply lossless uint8 RGB."""
    rgb = rgb.to(device)
    if rgb.dtype == torch.uint8:
        return rgb.float().div_(127.5).sub_(1.)
    if not rgb.is_floating_point():
        raise TypeError("Decoder RGB must be uint8 or normalized floating point")
    return torch.nan_to_num(rgb, nan=0., posinf=0., neginf=0.)


def mot_mask_kwargs(model, states, lengths, device):
    if not highres_dualview(model):
        return {"attention_mask": model._build_mot_attention_mask(states, lengths, device)}
    # Native G is isolated from this prefix in BOTH directions and uses
    # unmasked SDPA. Construct [motion,camera,R,action,camera-action] directly.
    from .disentangled_stage1 import build_disentangled_attention_mask
    h = model.horizon
    nr = states["video"]["meta"]["reference_token_count"]
    if (list(states) != ["latent", "video", "action"] or lengths["latent"] != 2*h
            or lengths["action"] != 2*h or lengths["video"] <= nr):
        raise ValueError("Invalid high-resolution native I2V token groups")
    z = states["latent"]
    prefix = build_disentangled_attention_mask(horizon=h, sink_tokens=0,
        video_seq_len=nr, video_tokens_per_frame=nr, device=device,
        latent_keep=z.get("latent_keep"), drop_motion=z.get("drop_motion", False),
        drop_camera=z.get("drop_camera", False), video_latent_self_attention=False)
    return {"attention_mask": None, "native_prefix_attention_mask": prefix}


@contextmanager
def evaluation_horizon(model, horizon):
    """Call-scoped 13/61 regression; no parameter or persisted contract changes."""
    if model.training:
        raise ValueError("Temporary horizon selection is evaluation-only")
    options = long_sequence_config(model.cfg)
    if options is None or horizon not in (12, 60):
        raise ValueError("Long evaluation requires horizon12 or60")
    saved = (model.horizon, model.cfg.action_horizon, model.group_slices,
             model.long_sequence_options, model.cfg.disentangled_stage1)
    try:
        selected = dict(options, num_encoder_chunks=horizon // 12, generation_horizon=horizon)
        model.horizon = model.cfg.action_horizon = horizon
        model.group_slices = {"motion": slice(0, horizon), "camera": slice(horizon, 2 * horizon)}
        model.long_sequence_options = selected
        model.cfg.disentangled_stage1 = dict(saved[-1], long_sequence=selected)
        yield model
    finally:
        (model.horizon, model.cfg.action_horizon, model.group_slices,
         model.long_sequence_options, model.cfg.disentangled_stage1) = saved


def long_sequence_config(cfg):
    options = dict((getattr(cfg, "disentangled_stage1", None) or {}).get("long_sequence") or {})
    if not options.get("enabled", False):
        return None
    if options.get("protocol") != PROTOCOL:
        raise ValueError("Unsupported long-sequence protocol")
    if options.get("highres_spatial_protocol") not in (None, HIGHRES_PROTOCOL):
        raise ValueError("Unsupported high-resolution spatial protocol")
    chunk = int(options.get("encoder_chunk_horizon", 12))
    count = int(options.get("num_encoder_chunks", 5))
    horizon = int(options.get("generation_horizon", 60))
    if chunk != 12 or count not in (1, 5) or horizon != chunk * count:
        raise ValueError("Long sequence requires five 13-frame chunks (or explicit single-chunk regression)")
    if int(cfg.action_horizon) != horizon or int(cfg.video_sample_stride) != 1:
        raise ValueError("Long sequence action horizon and RGB sampling must match generation")
    if int(cfg.vae_temporal_downsample_factor) != 4:
        raise ValueError("Long sequence requires temporal VAE factor 4")
    if int((cfg.disentangled_stage1 or {}).get("sink_tokens", 0)) != 0:
        raise ValueError("Chunk-local protocol has no sink")
    if int(options.get("encoder_batch_chunk_size", 0)) < 0:
        raise ValueError("encoder_batch_chunk_size must be nonnegative")
    return options


def chunk_frames(value, chunk_horizon=12):
    """[B,1+K*H,...] -> [B*K,H+1,...], retaining shared boundaries."""
    b, frames = value.shape[:2]
    if (frames - 1) % chunk_horizon:
        raise ValueError("Video must contain an integral number of overlapping encoder chunks")
    chunks = (frames - 1) // chunk_horizon
    return torch.stack([value[:, i * chunk_horizon:i * chunk_horizon + chunk_horizon + 1]
                        for i in range(chunks)], 1).reshape(b * chunks, chunk_horizon + 1, *value.shape[2:])


def assemble_latents(value, batch_size, chunks, horizon=12):
    if value.shape[:2] != (batch_size * chunks, 2 * horizon):
        raise ValueError("Each encoder chunk must produce motion12 + camera12, without new queries")
    value = value.reshape(batch_size, chunks, 2 * horizon, value.shape[-1])
    return torch.cat((value[:, :, :horizon].flatten(1, 2),
                      value[:, :, horizon:].flatten(1, 2)), 1)


def chunk_mask_diagnostics(diagnostics, chunk_horizon=12):
    """Slice ONE full-window mask draw, never redraw at chunk boundaries."""
    b, frames = diagnostics["motion"]["body"].shape[:2]
    chunks = (frames - 1) // chunk_horizon
    def sliced(value):
        if isinstance(value, (torch.Tensor, np.ndarray)) and value.ndim and value.shape[0] == b:
            is_numpy = isinstance(value, np.ndarray)
            tensor = torch.as_tensor(value)
            if tensor.ndim >= 2 and tensor.shape[1] == frames:
                tensor = chunk_frames(tensor, chunk_horizon)
            else:
                tensor = tensor.repeat_interleave(chunks, 0)
            return tensor.numpy() if is_numpy else tensor
        return value
    result = dict(diagnostics, stats=dict(diagnostics["stats"]))
    for branch in ("motion", "camera"):
        source = diagnostics[branch]
        result[branch] = {key: sliced(value) for key, value in source.items() if key != "geometry"}
        result[branch]["stats"] = dict(source["stats"])
        # Geometry includes batch-dependent footprints/cell areas, plus the
        # scalar parameter vector (which must not be repeated as a batch).
        result[branch]["geometry"] = {
            key: value if key == "parameters" else sliced(value)
            for key, value in source["geometry"].items()}
    return result


def local_video_latent_mask(*, video_tokens, reference_tokens, tokens_per_frame,
                           horizon, chunk_horizon=12, device=None):
    """Direct control only: R/G0 none; each three future planes read 12+12."""
    if horizon % chunk_horizon or video_tokens % tokens_per_frame:
        raise ValueError("Invalid video/chunk token grid")
    result = torch.zeros(video_tokens, 2 * horizon, dtype=torch.bool, device=device)
    generation_planes = (video_tokens - reference_tokens) // tokens_per_frame
    # Action-only prediction may create just R+G0.
    if generation_planes not in (1, horizon // 4 + 1):
        raise ValueError("Joint decoder grid must contain 1 + horizon/4 planes")
    for plane in range(1, generation_planes):
        chunk = (plane - 1) // (chunk_horizon // 4)
        rows = slice(reference_tokens + plane * tokens_per_frame,
                     reference_tokens + (plane + 1) * tokens_per_frame)
        columns = slice(chunk * chunk_horizon, (chunk + 1) * chunk_horizon)
        result[rows, columns] = True
        result[rows, horizon + columns.start:horizon + columns.stop] = True
    return result


def encode_chunked_teacher(model, batch, *, detach, mode, seed=None, motion_zero_region=None,
                          donor_motion_only=False):
    options = long_sequence_config(model.cfg)
    if options is None:
        raise ValueError("Chunk encoder is opt-in")
    if mode not in ("none", "dual"):
        raise ValueError("Long-sequence teacher supports the unchanged dual mask or explicit no-mask ablation")
    from .video_augmentation import augment_video_batch, make_stage1_dual_views
    from .dual_featuremask import mask_dual_feature_sources
    if donor_motion_only:
        if (not model.training or mode != "dual" or not highres_dualview(model)
                or any(k in batch for k in ("decoder_obs", "decoder_future_obs"))):
            raise ValueError("Cross donor must be a training-only, low-resolution dual-mask window")
        # The donor has no text/decoder preparation path. Accept either the
        # worker's packed uint8 pixels or the existing normalized RGB tensors.
        obs, future = (decoder_pixels(torch.as_tensor(batch[key]), model.device)
                       for key in ("obs", "future_obs"))
    else:
        obs = torch.nan_to_num(batch["obs"].to(model.device), nan=0., posinf=0., neginf=0.)
        future = torch.nan_to_num(batch["future_obs"].to(model.device), nan=0., posinf=0., neginf=0.)
    horizon, chunks = int(options["generation_horizon"]), int(options["num_encoder_chunks"])
    if future.shape[1] != horizon:
        raise ValueError("Long teacher RGB length differs from the declared protocol")
    if getattr(model, "_prepare_teacher_extra_encoder", None) is not None:
        raise ValueError("Motion-only spatial view augmentation is not part of chunk13_joint61_v1")
    augment = getattr(model, "stage1_video_augmentation", {}) or {}
    wants_target = not donor_motion_only and not getattr(model, "_i2v_features_only", False)
    if options.get("highres_spatial_protocol") == HIGHRES_PROTOCOL:
        if obs.shape[1:] != (3, *ENCODER_HW) or future.shape[2:] != obs.shape[1:]:
            raise ValueError("High-resolution phase retains 256x320 teacher RGB and feature masks")
        enc_obs, enc_future = obs, future
        dec_obs = dec_future = None
        if wants_target:
            first, rest = batch.get("decoder_obs"), batch.get("decoder_future_obs")
            if (first is None or rest is None or first.shape != (len(obs), 3, *DECODER_HW)
                    or rest.shape != (len(obs), horizon, 3, *DECODER_HW)):
                raise ValueError("High-resolution VAE target requires independent 480x832 decoder_obs/decoder_future_obs")
            dec_obs, dec_future = decoder_pixels(first, model.device), decoder_pixels(rest, model.device)
        if model.training and augment.get("enabled", False):
            if augment.get("layout") != "single_view":
                raise ValueError("High-resolution dual views require single-view video augmentation")
            enc = augment_video_batch(torch.cat((enc_obs[:, None], enc_future), 1),
                                      config=augment, view_name="encoder_view")
            enc_obs, enc_future = enc[:, 0], enc[:, 1:]
            if wants_target:
                dec = augment_video_batch(torch.cat((dec_obs[:, None], dec_future), 1),
                    config=augment, view_name="decoder_view", frame_chunk_size=4)
                dec_obs, dec_future = dec[:, 0], dec[:, 1:]
    elif model.training and augment.get("enabled", False):
        enc_obs, enc_future, dec_obs, dec_future = make_stage1_dual_views(obs, future, config=augment)
    else:
        enc_obs = dec_obs = obs
        enc_future = dec_future = future
    video = chunk_frames(torch.cat((enc_obs[:, None], enc_future), 1))
    limit = int(options.get("encoder_batch_chunk_size", 0)) or len(video)
    features = {}
    # Only frozen encoders are chunked. All rows share one Q-Former call below;
    # default is B*5 batching, never a per-training-sample loop.
    with torch.no_grad():
        for start in range(0, len(video), limit):
            part = video[start:start + limit]
            wan, _ = model.wan_vfm.encode_targets(part[:, 0], part[:, 1:])
            if wan.shape[2] != 4:
                raise ValueError("13-frame teacher VAE must produce four temporal positions")
            sampled = part[:, (0, 4, 8, 12)]
            local = {name: encoder(sampled[:, 0], sampled[:, 1:])
                     for name, encoder in model.raev2.items()}
            if "wan2_2_vae" in model.compressor.feature_order:
                local["wan2_2_vae"] = wan
            for name, value in local.items():
                features.setdefault(name, []).append(value)
        features = {name: torch.cat(values) for name, values in features.items()}
        target = None
        if wants_target:
            target = model._prepare_video_target_and_image_condition(dec_obs, dec_future)
            if target.shape[2] != horizon // 4 + 1:
                raise ValueError("The decoder must encode the full continuous video, not independent chunks")
    motion = camera = None
    diagnostics = None
    if mode == "dual":
        full_diagnostics = model._sample_dual_featuremask(batch, seed=seed)
        diagnostics = chunk_mask_diagnostics(full_diagnostics)
        mask_options = {"motion_only": True} if donor_motion_only else {}
        motion, camera = mask_dual_feature_sources(features, diagnostics, **mask_options)
        diagnostics["full_window"] = full_diagnostics
    if motion_zero_region is not None:
        if motion_zero_region != "top-left-quarter" or motion is None:
            raise ValueError("Extra motion erasure requires explicit dual mode and top-left-quarter")
        from .motion_featuremask import zero_top_left_features
        motion = zero_top_left_features(motion, 13, *obs.shape[-2:])
    if donor_motion_only:
        # The query groups are isolated; these are precisely the motion
        # queries, without allocating a camera Q-Former graph or touching
        # A's self diagnostics / native I2V conditioning.
        z = model.compressor.motion_from_features(motion)
        if z.shape[:2] != (len(obs) * chunks, 12):
            raise ValueError("Expected 12 pre-expert motion tokens per donor chunk")
        z = z.reshape(len(obs), horizon, -1)
        return z.detach() if detach else z, None, horizon, horizon // 4
    z = model.compressor(None, None, 12, 3, feature_sources=features,
                         motion_feature_sources=motion, camera_feature_sources=camera)
    z = assemble_latents(z, len(obs), chunks)
    model._featuremask_diagnostics = diagnostics
    return z.detach() if detach else z, target, horizon, horizon // 4
