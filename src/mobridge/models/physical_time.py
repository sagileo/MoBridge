"""Opt-in, per-sample physical clocks for the existing three-axis MoT RoPE.

The clock is data metadata, not diffusion time. No parameters, interpolation,
VFM position changes or mutable model-wide clock are introduced here.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

import torch


PROTOCOL = "physical_time_v1"
NATIVE_GRID_PROTOCOL = "wan_native_grid_v1"


def physical_time_config(config, *, expected_compression=None, expected_video_sample_stride=None):
    options = dict(config or {})
    if not options.get("enabled", False):
        return None
    if options.get("protocol") == NATIVE_GRID_PROTOCOL:
        if set(options) - {"enabled", "protocol", "reference_fps", "temporal_compression", "video_sample_stride"}:
            raise ValueError("Unknown native-grid time configuration field")
        # This clock measures sampled video grid positions, not seconds. Raw
        # timestamps remain present for playback and physical motion losses.
        if options.get("reference_fps") is not None:
            raise ValueError("Native-grid RoPE requires reference_fps=null; FPS is not its position scale")
        stride = float(options.get("video_sample_stride", 0))
        compression = float(options.get("temporal_compression", 0))
        if any(not math.isfinite(v) or v < 1 or int(v) != v for v in (stride, compression)):
            raise ValueError("Native-grid sample stride and compression must be positive integers")
        if expected_compression is not None and compression != expected_compression:
            raise ValueError("Native-grid compression differs from the generation VAE")
        if expected_video_sample_stride is not None and stride != expected_video_sample_stride:
            raise ValueError("Native-grid video_sample_stride differs from RGB sampling")
        return dict(enabled=True, protocol=NATIVE_GRID_PROTOCOL,
                    temporal_compression=int(compression), video_sample_stride=int(stride))
    if set(options) - {"enabled", "protocol", "reference_fps", "temporal_compression"}:
        raise ValueError("Unknown physical_time configuration field")
    if options.get("protocol") != PROTOCOL:
        raise ValueError("Physical time requires protocol=physical_time_v1")
    fps = float(options.get("reference_fps", 30.))
    compression = float(options.get("temporal_compression", 4.))
    if (not math.isfinite(fps) or fps <= 0 or not math.isfinite(compression)
            or compression <= 0 or int(compression) != compression):
        raise ValueError("Physical time reference_fps/compression must be positive and finite")
    if expected_compression is not None and compression != expected_compression:
        raise ValueError("Physical time compression differs from the generation VAE")
    return dict(enabled=True, protocol=PROTOCOL, reference_fps=fps,
                temporal_compression=int(compression))


def model_time_config(model):
    groups = getattr(model.cfg, "disentangled_stage1", None) or {}
    return physical_time_config(groups.get("physical_time"),
        expected_compression=int(model.cfg.vae_temporal_downsample_factor),
        expected_video_sample_stride=int(model.cfg.video_sample_stride))


def validate_frame_times(value, *, batch_size, horizon, device=None):
    """Validate once per outer forward/inference, not once per DiT layer.

    Tail padding continues the clock; its target validity is handled by the
    existing loss masks. Repeated timestamps are not a padding convention.
    """
    if value is None:
        raise ValueError("physical_time_v1 requires explicit frame_times_sec")
    times = torch.as_tensor(value)
    if (not times.is_floating_point() or times.ndim != 2
            or tuple(times.shape) != (batch_size, horizon + 1)):
        raise ValueError(f"frame_times_sec must be floating point [B,{horizon + 1}]")
    if (not bool(torch.isfinite(times).all()) or bool((times[:, 0].abs() > 1e-6).any())
            or bool((times[:, 1:] <= times[:, :-1]).any())):
        raise ValueError("frame_times_sec must be finite, start at zero and strictly increase")
    # Metadata must not become a learnable clock or share mutable caller state.
    return times.detach().to(device=device, dtype=torch.float32).clone()


def model_time_kwargs(model, batch=None, *, frame_times_sec=None, batch_size=None,
                      external_latent=False):
    """Return nothing for old tasks, preserving old signatures/test doubles.

    With external latents the source clock is mandatory. The batch may belong
    to a different target: never silently infer the source clock from it.
    """
    if model_time_config(model) is None:
        return {}
    if frame_times_sec is None and not external_latent and isinstance(batch, Mapping):
        frame_times_sec = batch.get("frame_times_sec")
    if external_latent and frame_times_sec is None:
        raise ValueError("External latent_groups/world_latent require explicit source_frame_times_sec")
    if batch_size is None:
        batch_size = len(batch["context"])
    return dict(frame_times_sec=validate_frame_times(frame_times_sec, batch_size=batch_size,
                                                   horizon=model.horizon, device=model.device))


def time_positions(frame_times_sec, options):
    if options.get("protocol") == NATIVE_GRID_PROTOCOL:
        positions = torch.arange(frame_times_sec.shape[1], device=frame_times_sec.device, dtype=torch.float64)
        positions = positions / (options["video_sample_stride"] * options["temporal_compression"])
        return positions.unsqueeze(0).expand(len(frame_times_sec), -1)
    return frame_times_sec.to(torch.float64) * (options["reference_fps"] / options["temporal_compression"])


def video_frame_rates(frame_times_sec, *, video_sample_stride=1, video_is_pad=None):
    """Playback rates for decoded RGB frames, not VAE-latent endpoints.

    Native-FPS samples are not interpolated. A constant-FPS writer uses the
    median source interval; the complete clock is retained in trace metadata.
    Padding can be excluded when it belongs to this same source. An all-pad
    tail still has a defined continued source clock, used as a fallback.
    """
    times = torch.as_tensor(frame_times_sec).detach().cpu().double()
    stride = int(video_sample_stride)
    if stride < 1 or stride != video_sample_stride or times.ndim != 2:
        raise ValueError("Video playback requires a [B,T] source clock and positive integer stride")
    times = times[:, ::stride]
    intervals = times[:, 1:] - times[:, :-1]
    if (not intervals.shape[1] or not bool(torch.isfinite(intervals).all())
            or bool((intervals <= 0).any())):
        raise ValueError("Video playback source intervals must be positive and finite")
    valid = torch.ones_like(intervals, dtype=torch.bool)
    if video_is_pad is not None:
        pad = torch.as_tensor(video_is_pad, dtype=torch.bool).cpu()
        if pad.shape != times.shape:
            raise ValueError("Playback padding must describe the source decoded video frames")
        valid = ~pad[:, 1:] & ~pad[:, :-1]
    return [float(1 / torch.quantile(dt[keep] if bool(keep.any()) else dt, .5))
            for dt, keep in zip(intervals, valid)]


def sequence_rope(expert, positions, spatial_sentinel):
    """[B,S] physical positions -> [B,S,1,D/2] complex frequencies."""
    if positions.ndim != 2:
        raise ValueError("Batched sequence RoPE positions must be [B,S]")
    phase = torch.cat((
        positions[..., None] * expert.rope_3d_f_base.to(positions.device),
        torch.full_like(positions[..., None], spatial_sentinel) * expert.rope_3d_h_base.to(positions.device),
        torch.full_like(positions[..., None], spatial_sentinel) * expert.rope_3d_w_base.to(positions.device),
    ), dim=-1).float()
    return torch.polar(torch.ones_like(phase), phase).unsqueeze(-2)


def video_rope(expert, grid_size, frame_times_sec, options, *, video_sample_stride):
    """Use causal VAE endpoint times (0,4,...), retaining Wan's spatial grid."""
    frames, height, width = (int(v) for v in grid_size)
    stride = int(video_sample_stride) * options["temporal_compression"]
    if stride < 1 or (frames != 1 and (frames - 1) * stride != frame_times_sec.shape[1] - 1):
        raise ValueError("Physical video clock does not match the VAE temporal grid")
    if options.get("protocol") == NATIVE_GRID_PROTOCOL:
        if video_sample_stride != options["video_sample_stride"]:
            raise ValueError("Native-grid RoPE video_sample_stride differs from RGB sampling")
        # Reuse the original Wan frequency table rather than re-evaluating a
        # floating-point time formula. This is exactly the native f/h/w grid.
        f, h, w = (axis[:length].to(frame_times_sec.device)
                   for axis, length in zip(expert.freqs, (frames, height, width)))
        if (len(f), len(h), len(w)) != (frames, height, width):
            raise ValueError("Native-grid RoPE exceeds Wan's frequency table")
        native = torch.cat((f[:, None, None].expand(frames, height, width, -1),
                            h[None, :, None].expand(frames, height, width, -1),
                            w[None, None, :].expand(frames, height, width, -1)), dim=-1)
        return native.reshape(1, frames * height * width, 1, -1).expand(len(frame_times_sec), -1, -1, -1)
    indices = torch.arange(frames, device=frame_times_sec.device) * stride
    positions = time_positions(frame_times_sec, options).index_select(1, indices)
    temporal_dim = int(expert.attn_head_dim) - 2 * (int(expert.attn_head_dim) // 3)
    base = 10000. ** (-torch.arange(0, temporal_dim, 2, device=positions.device,
                                   dtype=torch.float64) / temporal_dim)
    phase = positions[..., None] * base
    temporal = torch.polar(torch.ones_like(phase), phase)
    vertical = expert.freqs[1][:height].to(positions.device)
    horizontal = expert.freqs[2][:width].to(positions.device)
    if len(vertical) != height or len(horizontal) != width:
        raise ValueError("Physical video RoPE exceeds Wan's spatial frequency table")
    batch = len(positions)
    return torch.cat((
        temporal[:, :, None, None].expand(batch, frames, height, width, -1),
        vertical[None, None, :, None].expand(batch, frames, height, width, -1),
        horizontal[None, None, None, :].expand(batch, frames, height, width, -1),
    ), dim=-1).reshape(batch, frames * height * width, 1, -1)


def rope_sequence_length(freqs):
    if freqs.ndim not in (3, 4) or freqs.shape[-2] != 1:
        raise ValueError("RoPE must be [S,1,D/2] or [B,S,1,D/2]")
    return freqs.shape[-3]


def slice_rope(freqs, start, stop=None):
    rope_sequence_length(freqs)
    return freqs[..., start:stop, :, :]


def concat_rope(parts):
    for part in parts:
        rope_sequence_length(part)
    batched = [part for part in parts if part.ndim == 4]
    if not batched:
        return torch.cat(parts, dim=0)
    batch = len(batched[0])
    if any(len(part) != batch for part in batched):
        raise ValueError("Cannot merge RoPE clocks with different batch sizes")
    return torch.cat([part if part.ndim == 4 else part[None].expand(batch, -1, -1, -1)
                      for part in parts], dim=1)
