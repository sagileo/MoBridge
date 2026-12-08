from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
from torch.nn import functional as torch_F
from torchvision.transforms import _functional_tensor as transforms_tensor
from torchvision.transforms import functional as transforms_F
from torchvision.transforms import v2


ROBOTWIN_MAIN_VIEW_HEIGHT = 256
ROBOTWIN_MAIN_VIEW_WIDTH = 320


def validate_stage1_video_augmentation(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate and materialize the Stage-I dual-view augmentation config."""

    cfg = dict(config or {})
    cfg.setdefault("enabled", False)
    # Keep the existing switch for saved configs; it now batches crop + color.
    cfg.setdefault("batched_color_jitter", True)
    cfg.setdefault("layout", "robotwin")
    cfg.setdefault("encoder_view", {})
    cfg.setdefault("decoder_view", {})
    cfg.setdefault("crop_scale", [0.8, 1.0])
    cfg.setdefault("crop_relative_ratio", [1.0, 1.3])
    cfg.setdefault("brightness", 0.2)
    cfg.setdefault("contrast", 0.2)
    cfg.setdefault("saturation", 0.25)
    cfg.setdefault("hue", 0.20)

    for view_name in ("encoder_view", "decoder_view"):
        view_cfg = dict(cfg[view_name] or {})
        view_cfg.setdefault("crop_prob", 1.0)
        view_cfg.setdefault("color_jitter_prob", 1.0)
        for key in ("crop_prob", "color_jitter_prob"):
            value = float(view_cfg[key])
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"stage1_video_augmentation.{view_name}.{key} must be in [0,1], got {value}"
                )
            view_cfg[key] = value
        cfg[view_name] = view_cfg

    for key in ("crop_scale", "crop_relative_ratio"):
        values = tuple(float(value) for value in cfg[key])
        if len(values) != 2 or not all(math.isfinite(value) and value > 0.0 for value in values):
            raise ValueError(f"stage1_video_augmentation.{key} must contain two positive values")
        if values[0] > values[1]:
            raise ValueError(f"stage1_video_augmentation.{key} must be ordered low-to-high")
        cfg[key] = values

    for key in ("brightness", "contrast", "saturation"):
        value = float(cfg[key])
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"stage1_video_augmentation.{key} must be finite and non-negative")
        cfg[key] = value
    hue = float(cfg["hue"])
    if not math.isfinite(hue) or not 0.0 <= hue <= 0.5:
        raise ValueError("stage1_video_augmentation.hue must be in [0,0.5]")
    cfg["hue"] = hue
    cfg["enabled"] = bool(cfg["enabled"])
    cfg["batched_color_jitter"] = bool(cfg["batched_color_jitter"])
    cfg["layout"] = str(cfg["layout"]).strip().lower()
    if cfg["layout"] not in {"robotwin", "single_view"}:
        raise ValueError(
            "stage1_video_augmentation.layout must be 'robotwin' or "
            f"'single_view', got {cfg['layout']!r}"
        )
    return cfg


def _apply_color_jitter(
    clip: torch.Tensor, cfg: Mapping[str, Any]
) -> tuple[torch.Tensor, dict[str, Any]]:
    brightness = float(cfg["brightness"])
    contrast = float(cfg["contrast"])
    saturation = float(cfg["saturation"])
    hue = float(cfg["hue"])
    order, brightness_factor, contrast_factor, saturation_factor, hue_factor = (
        v2.ColorJitter.get_params(
            brightness=[max(0.0, 1.0 - brightness), 1.0 + brightness],
            contrast=[max(0.0, 1.0 - contrast), 1.0 + contrast],
            saturation=[max(0.0, 1.0 - saturation), 1.0 + saturation],
            hue=[-hue, hue],
        )
    )
    output = ((clip + 1.0) * 0.5).clamp(0.0, 1.0)
    for operation in order.tolist():
        if operation == 0:
            output = transforms_F.adjust_brightness(output, brightness_factor)
        elif operation == 1:
            output = transforms_F.adjust_contrast(output, contrast_factor)
        elif operation == 2:
            output = transforms_F.adjust_saturation(output, saturation_factor)
        elif operation == 3:
            output = transforms_F.adjust_hue(output, hue_factor)
    return output.mul(2.0).sub(1.0).clamp(-1.0, 1.0), {
        "operation_order": order.tolist(),
        "brightness_factor": float(brightness_factor),
        "contrast_factor": float(contrast_factor),
        "saturation_factor": float(saturation_factor),
        "hue_factor": float(hue_factor),
    }


def augment_robotwin_clip(
    clip: torch.Tensor,
    *,
    config: Mapping[str, Any],
    view_name: str,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Augment one normalized RobotWin mosaic clip with time-consistent parameters.

    Args:
        clip: ``[T,C,384,320]`` float tensor in ``[-1,1]``.
    """

    cfg = validate_stage1_video_augmentation(config)
    if view_name not in {"encoder_view", "decoder_view"}:
        raise ValueError(f"Unsupported augmentation view {view_name!r}")
    if clip.ndim != 4 or tuple(clip.shape[-2:]) != (384, 320):
        raise ValueError(
            "RobotWin LaWAM augmentation expects [T,C,384,320], got "
            f"{tuple(clip.shape)}"
        )
    if not clip.is_floating_point():
        raise TypeError("RobotWin LaWAM training augmentation expects a floating-point clip")

    view_cfg = cfg[view_name]
    crop_applied = bool(torch.rand(()) < float(view_cfg["crop_prob"]))
    color_applied = bool(torch.rand(()) < float(view_cfg["color_jitter_prob"]))
    output = clip
    crop_box = [0, 0, ROBOTWIN_MAIN_VIEW_WIDTH, ROBOTWIN_MAIN_VIEW_HEIGHT]

    if crop_applied:
        main_view = output[:, :, :ROBOTWIN_MAIN_VIEW_HEIGHT, :]
        wrist_views = output[:, :, ROBOTWIN_MAIN_VIEW_HEIGHT:, :]
        main_aspect = ROBOTWIN_MAIN_VIEW_WIDTH / ROBOTWIN_MAIN_VIEW_HEIGHT
        absolute_ratio = [main_aspect * value for value in cfg["crop_relative_ratio"]]
        top, left, height, width = v2.RandomResizedCrop.get_params(
            main_view,
            scale=list(cfg["crop_scale"]),
            ratio=absolute_ratio,
        )
        augmented_main = transforms_F.resized_crop(
            main_view,
            top=top,
            left=left,
            height=height,
            width=width,
            size=[ROBOTWIN_MAIN_VIEW_HEIGHT, ROBOTWIN_MAIN_VIEW_WIDTH],
            interpolation=transforms_F.InterpolationMode.BILINEAR,
            antialias=True,
        )
        output = torch.cat([augmented_main, wrist_views], dim=-2)
        crop_box = [int(left), int(top), int(width), int(height)]

    color_metadata: dict[str, Any] | None = None
    if color_applied:
        output, color_metadata = _apply_color_jitter(output, cfg)

    return output, {
        "crop_applied": crop_applied,
        "color_jitter_applied": color_applied,
        "crop_box_xywh": crop_box,
        "color_jitter": color_metadata,
    }


def augment_single_view_clip(
    clip: torch.Tensor,
    *,
    config: Mapping[str, Any],
    view_name: str,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Augment a normal single-camera clip with time-consistent parameters."""

    cfg = validate_stage1_video_augmentation(config)
    if view_name not in {"encoder_view", "decoder_view"}:
        raise ValueError(f"Unsupported augmentation view {view_name!r}")
    if clip.ndim != 4:
        raise ValueError(f"Single-view augmentation expects [T,C,H,W], got {tuple(clip.shape)}")
    if not clip.is_floating_point():
        raise TypeError("Single-view training augmentation expects a floating-point clip")

    view_cfg = cfg[view_name]
    crop_applied = bool(torch.rand(()) < float(view_cfg["crop_prob"]))
    color_applied = bool(torch.rand(()) < float(view_cfg["color_jitter_prob"]))
    output = clip
    height, width = map(int, clip.shape[-2:])
    crop_box = [0, 0, width, height]
    if crop_applied:
        aspect = width / height
        absolute_ratio = [aspect * value for value in cfg["crop_relative_ratio"]]
        top, left, crop_height, crop_width = v2.RandomResizedCrop.get_params(
            output,
            scale=list(cfg["crop_scale"]),
            ratio=absolute_ratio,
        )
        output = transforms_F.resized_crop(
            output,
            top=top,
            left=left,
            height=crop_height,
            width=crop_width,
            size=[height, width],
            interpolation=transforms_F.InterpolationMode.BILINEAR,
            antialias=True,
        )
        crop_box = [int(left), int(top), int(crop_width), int(crop_height)]

    color_metadata = None
    if color_applied:
        output, color_metadata = _apply_color_jitter(output, cfg)
    return output, {
        "crop_applied": crop_applied,
        "color_jitter_applied": color_applied,
        "crop_box_xywh": crop_box,
        "color_jitter": color_metadata,
    }


def _apply_resized_crop_batch(
    video: torch.Tensor,
    *,
    crop_boxes: list[list[int]],
    apply_mask: list[bool],
    layout: str,
) -> torch.Tensor:
    """Batched equivalent of the clip APIs' bilinear antialiased resized crop.

    RandomResizedCrop always selects an in-bounds sub-image, resized back to
    its original size. Thus both axes only upsample (or stay unchanged), where
    the antialiased triangle filter has unit support, i.e. bilinear sampling.
    Clamp coordinates to each *crop's* border, not the full image's border.
    """
    if not any(apply_mask):
        return video
    main = video[..., :ROBOTWIN_MAIN_VIEW_HEIGHT, :] if layout == "robotwin" else video
    batch, frames, channels, height, width = main.shape
    dtype = torch.float64 if video.dtype == torch.float64 else torch.float32
    boxes = torch.tensor(crop_boxes, device=video.device, dtype=dtype)
    left, top, crop_width, crop_height = boxes.unbind(dim=1)
    y = (torch.arange(height, device=video.device, dtype=dtype)[None] + 0.5) * (crop_height[:, None] / height) - 0.5
    x = (torch.arange(width, device=video.device, dtype=dtype)[None] + 0.5) * (crop_width[:, None] / width) - 0.5
    y = torch.minimum(y.clamp_min(0), crop_height[:, None] - 1) + top[:, None]
    x = torch.minimum(x.clamp_min(0), crop_width[:, None] - 1) + left[:, None]
    y = 2 * (y + 0.5) / height - 1
    x = 2 * (x + 0.5) / width - 1
    grid = torch.stack((x[:, None, :].expand(-1, height, -1), y[:, :, None].expand(-1, -1, width)), dim=-1)
    grid = grid[:, None].expand(-1, frames, -1, -1, -1).reshape(batch * frames, height, width, 2)
    cropped = torch_F.grid_sample(
        main.reshape(batch * frames, channels, height, width).to(dtype),
        grid, mode="bilinear", padding_mode="border", align_corners=False,
    ).reshape_as(main).to(video.dtype)
    mask = torch.tensor(apply_mask, device=video.device).view(-1, 1, 1, 1, 1)
    cropped = torch.where(mask, cropped, main)
    if layout == "robotwin":
        return torch.cat((cropped, video[..., ROBOTWIN_MAIN_VIEW_HEIGHT:, :]), dim=-2)
    return cropped


def _adjust_hue_batch(video: torch.Tensor, factors: torch.Tensor) -> torch.Tensor:
    if video.shape[2] == 1:
        return video
    # Match torchvision's float32 RGB/HSV conversion for every input dtype.
    hsv = transforms_tensor._rgb2hsv(video.float())
    h, s, v = hsv.unbind(dim=-3)
    h = (h + factors.to(device=video.device, dtype=h.dtype).view(-1, 1, 1, 1)) % 1.0
    return transforms_tensor._hsv2rgb(torch.stack((h, s, v), dim=-3)).to(video.dtype)


def _apply_color_jitter_batch(
    video: torch.Tensor,
    *,
    operation_order: torch.Tensor,
    factors: torch.Tensor,
    apply_mask: torch.Tensor,
) -> torch.Tensor:
    """Apply sampled color parameters to the entire runtime microbatch.

    ``operation_order`` contains a permutation of brightness/contrast/saturation
    (0/1/2), optionally hue (3), per sample; factors use that fixed order.
    Both have shape [B,3] or [B,4]. ``apply_mask`` has shape [B]. All pixel operations
    include the full B dimension, with coefficients broadcast across clip time.
    """

    # Scalar multiplication uses float32 opmath for half/bfloat16 pixels. Keep
    # coefficients in that precision, then round each product to the pixel dtype
    # before adding, matching torchvision's two scalar multiplications.
    # Sampling metadata stays on CPU; selecting hue rows must not introduce
    # per-stage CUDA synchronizations or compute four HSV passes for every clip.
    hue_rows = [
        torch.nonzero((operation_order[:, stage] == 3) & apply_mask, as_tuple=False).flatten()
        for stage in range(operation_order.shape[1])
    ] if operation_order.shape[1] == 4 else [None] * 3
    factors = factors.to(dtype=torch.float64)
    coefficient_dtype = torch.float64 if video.dtype == torch.float64 else torch.float32
    inverse_factors = (1.0 - factors).to(device=video.device, dtype=coefficient_dtype)
    factors = factors.to(device=video.device, dtype=coefficient_dtype)
    operation_order = operation_order.to(device=video.device)
    apply_mask = apply_mask.to(device=video.device, dtype=torch.bool)
    output = ((video + 1.0) * 0.5).clamp(0.0, 1.0)
    for stage in range(operation_order.shape[1]):
        operation = operation_order[:, stage]
        factor = factors.gather(1, operation[:, None]).view(-1, 1, 1, 1, 1)
        inverse_factor = inverse_factors.gather(1, operation[:, None]).view(-1, 1, 1, 1, 1)
        if video.shape[2] == 3:
            red, green, blue = output.unbind(dim=-3)
            gray = (0.2989 * red + 0.587 * green + 0.114 * blue).unsqueeze(-3)
        else:
            gray = output
        # torchvision contrast computes a separate grayscale spatial/channel
        # mean for each frame, never across the batch or temporal dimensions.
        mean = gray.mean(dim=(-3, -2, -1), keepdim=True)
        contrast = (operation == 1).view(-1, 1, 1, 1, 1)
        saturation = (operation == 2).view(-1, 1, 1, 1, 1)
        blend_target = torch.where(contrast, mean, torch.where(saturation, gray, 0.0))
        adjusted = (
            (factor * output).to(video.dtype)
            + (inverse_factor * blend_target).to(video.dtype)
        ).clamp(0.0, 1.0)
        # Saturation is an exact no-op for one-channel tensors in torchvision.
        previous = output
        output = torch.where(saturation, output, adjusted) if video.shape[2] == 1 else adjusted
        rows = hue_rows[stage]
        if rows is not None and rows.numel():
            rows = rows.to(device=video.device)
            hue_output = _adjust_hue_batch(previous.index_select(0, rows), factors.index_select(0, rows)[:, 3])
            output = output.index_copy(0, rows, hue_output)
    output = output.mul(2.0).sub(1.0).clamp(-1.0, 1.0)
    return torch.where(apply_mask.view(-1, 1, 1, 1, 1), output, video)


def augment_video_batch(
    video: torch.Tensor,
    *,
    config: Mapping[str, Any],
    view_name: str,
    frame_chunk_size: int = 0,
) -> torch.Tensor:
    """Augment normalized [B,T,C,H,W] clips, batching crop and color by default.

    Batch size is taken from ``video``, never a fixed augmentation chunk.
    CPU parameter sampling stays independent per sample, and each sample's
    parameters apply to all of its frames. Like the clip APIs, this function
    leaves handling the top-level ``enabled`` switch to its caller.
    """

    cfg = validate_stage1_video_augmentation(config)
    if view_name not in {"encoder_view", "decoder_view"}:
        raise ValueError(f"Unsupported augmentation view {view_name!r}")
    if video.ndim != 5:
        raise ValueError(f"Batch augmentation expects [B,T,C,H,W], got {tuple(video.shape)}")
    if not video.is_floating_point():
        raise TypeError("Batch training augmentation expects a floating-point video")
    if cfg["layout"] == "robotwin" and tuple(video.shape[-2:]) != (384, 320):
        raise ValueError(f"RobotWin augmentation expects spatial size [384,320], got {tuple(video.shape)}")
    if video.shape[0] == 0:
        return video
    if not cfg["batched_color_jitter"]:
        augment_clip = augment_robotwin_clip if cfg["layout"] == "robotwin" else augment_single_view_clip
        return torch.stack([augment_clip(clip, config=cfg, view_name=view_name)[0] for clip in video])
    if video.shape[2] not in (1, 3):
        raise ValueError("Batched color augmentation expects 1 or 3 channels")
    orders, sample_factors, apply_mask = [], [], []
    crop_boxes, crop_mask = [], []
    height, width = video.shape[-2:]
    if cfg["layout"] == "robotwin":
        height = ROBOTWIN_MAIN_VIEW_HEIGHT
    absolute_ratio = [width / height * value for value in cfg["crop_relative_ratio"]]
    brightness, contrast, saturation = (cfg[key] for key in ("brightness", "contrast", "saturation"))
    hue = cfg["hue"]
    for sample in video:
        # Only scalar parameter sampling loops over samples. Preserve legacy
        # CPU RNG order; all pixel transformations below operate on batches.
        crop_applied = bool(torch.rand(()) < cfg[view_name]["crop_prob"])
        applied = bool(torch.rand(()) < cfg[view_name]["color_jitter_prob"])
        crop_mask.append(crop_applied)
        if crop_applied:
            top, left, crop_height, crop_width = v2.RandomResizedCrop.get_params(
                sample[..., :height, :], scale=list(cfg["crop_scale"]), ratio=absolute_ratio,
            )
            crop_boxes.append([left, top, crop_width, crop_height])
        else:
            crop_boxes.append([0, 0, width, height])
        apply_mask.append(applied)
        if applied:
            order, brightness_factor, contrast_factor, saturation_factor, hue_factor = v2.ColorJitter.get_params(
                brightness=[max(0.0, 1.0 - brightness), 1.0 + brightness],
                contrast=[max(0.0, 1.0 - contrast), 1.0 + contrast],
                saturation=[max(0.0, 1.0 - saturation), 1.0 + saturation],
                hue=[-hue, hue],
            )
            # Skip the hue=0 identity instead of an RGB/HSV roundtrip.
            orders.append(order.tolist() if hue else [operation for operation in order.tolist() if operation != 3])
            sample_factors.append([brightness_factor, contrast_factor, saturation_factor] + ([hue_factor] if hue else []))
        else:
            orders.append([0, 1, 2, 3] if hue else [0, 1, 2])
            sample_factors.append([1.0, 1.0, 1.0, 0.0] if hue else [1.0, 1.0, 1.0])
    if not any(crop_mask) and not any(apply_mask):
        return video
    color = dict(operation_order=torch.tensor(orders, dtype=torch.long),
                 factors=torch.tensor(sample_factors, dtype=torch.float64),
                 apply_mask=torch.tensor(apply_mask, dtype=torch.bool))

    def pixels(frames):
        frames = _apply_resized_crop_batch(frames, crop_boxes=crop_boxes,
                                           apply_mask=crop_mask, layout=cfg["layout"])
        return _apply_color_jitter_batch(frames, **color) if any(apply_mask) else frames

    if 0 < frame_chunk_size < video.shape[1]:
        # Draw crop and color once per clip/view. Pixel ops are per frame;
        # chunk the large HSV intermediates without introducing temporal flicker.
        output = torch.empty_like(video)
        for start in range(0, video.shape[1], frame_chunk_size):
            rows = slice(start, start + frame_chunk_size)
            output[:, rows] = pixels(video[:, rows])
        return output
    return pixels(video)


def make_stage1_dual_views(
    obs: torch.Tensor,
    future_obs: torch.Tensor,
    *,
    config: Mapping[str, Any],
    history_obs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Dispatch Stage-I dual views by the configured spatial layout."""

    cfg = validate_stage1_video_augmentation(config)
    if history_obs is not None:
        return _make_stage1_history_views(obs, future_obs, history_obs, config=cfg)
    if cfg["layout"] == "robotwin":
        return make_robotwin_dual_views(obs, future_obs, config=cfg)
    if obs.ndim != 4 or future_obs.ndim != 5:
        raise ValueError(
            "Dual-view augmentation expects obs [B,C,H,W] and future_obs [B,T,C,H,W], "
            f"got {tuple(obs.shape)} and {tuple(future_obs.shape)}"
        )
    if not cfg["enabled"]:
        return obs, future_obs, obs, future_obs
    video = torch.cat([obs.unsqueeze(1), future_obs], dim=1)
    if cfg["batched_color_jitter"]:
        encoder_video = augment_video_batch(video, config=cfg, view_name="encoder_view")
        decoder_video = augment_video_batch(video, config=cfg, view_name="decoder_view")
        return encoder_video[:, 0], encoder_video[:, 1:], decoder_video[:, 0], decoder_video[:, 1:]
    encoder_video = torch.stack(
        [augment_single_view_clip(sample, config=cfg, view_name="encoder_view")[0] for sample in video]
    )
    decoder_video = torch.stack(
        [augment_single_view_clip(sample, config=cfg, view_name="decoder_view")[0] for sample in video]
    )
    return encoder_video[:, 0], encoder_video[:, 1:], decoder_video[:, 0], decoder_video[:, 1:]


def _make_stage1_history_views(
    obs: torch.Tensor,
    future_obs: torch.Tensor,
    history_obs: torch.Tensor,
    *,
    config: Mapping[str, Any],
) -> tuple[torch.Tensor, ...]:
    """Append decoder-only history without changing current-clip RNG order.

    The encoder still sees the original clip. History shares the decoder's
    sampled transformations, but contributes neither to parameter sampling nor
    per-frame contrast statistics. The legacy four-tensor API is untouched.
    """
    if obs.ndim != 4 or future_obs.ndim != 5 or history_obs.ndim != 5:
        raise ValueError("History dual views expect obs [B,C,H,W] and videos [B,T,C,H,W]")
    if (obs.shape[0] != future_obs.shape[0] or obs.shape[0] != history_obs.shape[0]
            or tuple(future_obs.shape[2:]) != tuple(obs.shape[1:])
            or tuple(history_obs.shape[2:]) != tuple(obs.shape[1:])):
        raise ValueError("History/obs/future_obs batch and spatial shapes must match")
    if history_obs.dtype != obs.dtype or history_obs.device != obs.device:
        raise ValueError("History and current RGB must use the same dtype and device")
    if not config["enabled"]:
        return obs, future_obs, obs, future_obs, history_obs
    video = torch.cat((obs[:, None], future_obs), dim=1)
    history_length = history_obs.shape[1]
    decoder_input = torch.cat((history_obs, video), dim=1)
    if config["batched_color_jitter"]:
        encoder_video = augment_video_batch(video, config=config, view_name="encoder_view")
        decoder_video = augment_video_batch(decoder_input, config=config, view_name="decoder_view")
    elif config["layout"] == "robotwin":
        # Preserve the old non-batched RobotWin encoder/decoder interleaving.
        pairs = [(augment_robotwin_clip(current, config=config, view_name="encoder_view")[0],
                  augment_robotwin_clip(extended, config=config, view_name="decoder_view")[0])
                 for current, extended in zip(video, decoder_input)]
        encoder_video = torch.stack([pair[0] for pair in pairs])
        decoder_video = torch.stack([pair[1] for pair in pairs])
    else:
        encoder_video = torch.stack([
            augment_single_view_clip(current, config=config, view_name="encoder_view")[0]
            for current in video])
        decoder_video = torch.stack([
            augment_single_view_clip(extended, config=config, view_name="decoder_view")[0]
            for extended in decoder_input])
    return (encoder_video[:, 0], encoder_video[:, 1:],
            decoder_video[:, history_length], decoder_video[:, history_length + 1:],
            decoder_video[:, :history_length])


def make_robotwin_dual_views(
    obs: torch.Tensor,
    future_obs: torch.Tensor,
    *,
    config: Mapping[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return encoder/decoder observations for a normalized RobotWin batch."""

    cfg = validate_stage1_video_augmentation(config)
    if obs.ndim != 4 or future_obs.ndim != 5:
        raise ValueError(
            "Dual-view augmentation expects obs [B,C,H,W] and future_obs [B,T,C,H,W], "
            f"got {tuple(obs.shape)} and {tuple(future_obs.shape)}"
        )
    if obs.shape[0] != future_obs.shape[0]:
        raise ValueError("obs and future_obs batch sizes must match")
    if not cfg["enabled"]:
        return obs, future_obs, obs, future_obs

    video = torch.cat([obs.unsqueeze(1), future_obs], dim=1)
    if cfg["batched_color_jitter"]:
        encoder_video = augment_video_batch(video, config=cfg, view_name="encoder_view")
        decoder_video = augment_video_batch(video, config=cfg, view_name="decoder_view")
        return encoder_video[:, 0], encoder_video[:, 1:], decoder_video[:, 0], decoder_video[:, 1:]
    encoder_clips = []
    decoder_clips = []
    for sample in video:
        encoder, _ = augment_robotwin_clip(
            sample, config=cfg, view_name="encoder_view"
        )
        decoder, _ = augment_robotwin_clip(
            sample, config=cfg, view_name="decoder_view"
        )
        encoder_clips.append(encoder)
        decoder_clips.append(decoder)
    encoder_video = torch.stack(encoder_clips, dim=0)
    decoder_video = torch.stack(decoder_clips, dim=0)
    return (
        encoder_video[:, 0],
        encoder_video[:, 1:],
        decoder_video[:, 0],
        decoder_video[:, 1:],
    )
