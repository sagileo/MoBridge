"""RGB-only 61-frame 832x480 video-driven control transfer."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


FRAMES = 61
CONTROL_SIZE = (320, 256)
OUTPUT_SIZE = (832, 480)


@dataclass
class Clip:
    rgb: np.ndarray
    times: np.ndarray
    display: list[Image.Image] | None = None

    @property
    def fps(self) -> float:
        return 1.0 / float(np.median(np.diff(self.times)))


def _fit_panel_height(image: Image.Image, target_h: int = OUTPUT_SIZE[1]) -> Image.Image:
    rgb = image.convert("RGB")
    w, h = rgb.size
    if h == target_h:
        return rgb
    new_w = max(2, int(round(w * (target_h / h))) // 2 * 2)
    return rgb.resize((new_w, target_h), Image.Resampling.BILINEAR)


def _comparison_font(size: int = 18):
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if os.path.isfile(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def build_comparison_frames(
    generated: list[Image.Image],
    motion: Clip,
    camera: Clip | None = None,
    *,
    static_camera: bool = False,
) -> list[Image.Image]:
    """Compose side-by-side comparison frames: [Source | Generated] or [Motion | Camera | Generated]."""
    target_h = generated[0].size[1]
    motion_frames = (
        [_fit_panel_height(im, target_h) for im in motion.display]
        if motion.display is not None
        else [_fit_panel_height(Image.fromarray(arr), target_h) for arr in motion.rgb]
    )
    motion_label = (
        "Motion Source"
        if camera is not None
        else ("Motion Source (Static Camera)" if static_camera else "Motion & Camera Source")
    )
    panels: list[tuple[str, list[Image.Image]]] = [
        (motion_label, motion_frames),
    ]
    if camera is not None:
        cam_frames = (
            [_fit_panel_height(im, target_h) for im in camera.display]
            if camera.display is not None
            else [_fit_panel_height(Image.fromarray(arr), target_h) for arr in camera.rgb]
        )
        panels.append(("Camera Source", cam_frames))
    panels.append(("Generated", [im.convert("RGB") for im in generated]))

    header_h = 32
    gap = 4
    widths = [frames[0].size[0] for _, frames in panels]
    total_w = sum(widths) + gap * (len(panels) - 1)
    total_w += total_w % 2
    total_h = header_h + target_h
    total_h += total_h % 2
    font = _comparison_font(18)

    out: list[Image.Image] = []
    for idx in range(len(generated)):
        canvas = Image.new("RGB", (total_w, total_h), (20, 20, 20))
        draw = ImageDraw.Draw(canvas)
        x = 0
        for (label, seq), w in zip(panels, widths):
            canvas.paste(seq[idx], (x, header_h))
            draw.text((x + w // 2, header_h // 2), label, fill=(240, 240, 240), font=font, anchor="mm")
            x += w + gap
        out.append(canvas)
    return out


def read_clip(path: Path, start: int = 0, stride: int = 1, fps: float | None = None) -> Clip:
    """Decode native frame ordinals with no interpolation or implicit tail padding."""
    import av

    if start < 0 or stride < 1 or (fps is not None and (not math.isfinite(fps) or fps <= 0)):
        raise ValueError("Start must be nonnegative and stride/FPS positive.")
    images, display_frames, stamps = [], [], []
    with av.open(str(path)) as stream:
        native = stream.streams.video[0]
        for i, frame in enumerate(stream.decode(native)):
            if i < start or (i - start) % stride:
                continue
            pil = frame.to_image().convert("RGB")
            images.append(np.asarray(pil.resize(CONTROL_SIZE, Image.Resampling.BILINEAR)))
            display_frames.append(_fit_panel_height(pil, OUTPUT_SIZE[1]))
            stamps.append(None if frame.time is None else float(frame.time))
            if len(images) == FRAMES:
                break
        native_rate = float(native.average_rate) if native.average_rate else 0.0
    if len(images) != FRAMES:
        raise ValueError(f"{path}: expected {FRAMES} sampled frames, got {len(images)} (start={start}, stride={stride}).")
    if fps is not None:
        times = np.arange(FRAMES, dtype=np.float64) / fps
    elif all(t is not None for t in stamps):
        times = np.asarray(stamps, dtype=np.float64) - stamps[0]
    elif native_rate > 0 and math.isfinite(native_rate):
        times = np.arange(FRAMES, dtype=np.float64) * (stride / native_rate)
    else:
        raise ValueError("Video has neither presentation timestamps nor FPS; provide --source-fps.")
    if not np.isfinite(times).all() or np.min(np.diff(times)) <= 0:
        raise ValueError("Invalid source frame timestamps; supply a verified clock with --source-fps.")
    return Clip(np.stack(images), times, display=display_frames)


def read_inputs(args) -> tuple[Clip, Clip | None, Image.Image]:
    motion = read_clip(args.motion_source, args.start, args.stride, args.source_fps)
    camera = None
    if args.camera_source is not None:
        camera = read_clip(args.camera_source, args.camera_start, args.camera_stride, args.source_fps)
        if not np.allclose(camera.times, motion.times, atol=0.005, rtol=0.001):
            raise ValueError("The two source clocks do not match. Use time-aligned clips; no implicit time warping.")
    with Image.open(args.target_image) as f:
        target = ImageOps.exif_transpose(f).convert("RGB")
    return motion, camera, target


def source_batch(rgb: np.ndarray) -> dict:
    import torch

    video = torch.from_numpy(rgb).permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)
    return {
        "obs": video[:1].contiguous(),
        "future_obs": video[None, 1:].contiguous(),
        "image_is_pad": torch.zeros((1, FRAMES), dtype=torch.bool),
    }


def text_features(directory: str | Path, prompt: str, device) -> dict:
    """Encode prompt and empty prompt with Wan UMT5 (512 tokens)."""
    import torch
    from mobridge.models.wan22.helpers.loader import _load_registered_model
    from mobridge.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer

    directory = Path(directory)
    tokenizer = HuggingfaceTokenizer(str(directory / "google/umt5-xxl"), seq_len=512, clean="whitespace")
    t5 = _load_registered_model(
        str(directory / "models_t5_umt5-xxl-enc-bf16.pth"),
        "wan_video_text_encoder",
        torch_dtype=torch.bfloat16,
        device=str(device),
    ).eval().requires_grad_(False)
    ids, mask = tokenizer([prompt, ""] if prompt else [""], return_mask=True, add_special_tokens=True)
    mask = mask.to(device=device, dtype=torch.bool)
    context = t5(ids.to(device), mask).to(dtype=torch.bfloat16)
    context = context.masked_fill(~mask[..., None], 0)
    return dict(
        context=context[:1],
        context_mask=mask[:1],
        empty_context=context[-1:],
        empty_context_mask=mask[-1:],
    )


def build_model(cfg: dict, checkpoint: Path, device):
    from dataclasses import fields
    from mobridge.checkpoint import STAGE2, load_weights
    from mobridge.models.world_latent_mot import WorldLatentMoTConfig, build_mobridge_model

    keys = {f.name for f in fields(WorldLatentMoTConfig)}
    model_cfg = WorldLatentMoTConfig(**{k: v for k, v in cfg.items() if k in keys})
    model_cfg.fastwam_initialization = dict(
        model_cfg.fastwam_initialization,
        skip_dit_load_from_pretrain=True,
        torch_dtype="bfloat16",
        device=str(device),
    )
    model_cfg.wan21_i2v = dict(model_cfg.wan21_i2v, device=str(device))
    for key in model_cfg.vfms["enabled"]:
        model_cfg.vfms[key] = dict(model_cfg.vfms[key], device=str(device))
    model = build_mobridge_model(model_cfg)
    step = load_weights(model, checkpoint, require_stage=STAGE2)
    print(f"Loaded MoBridge checkpoint{f' (step {step})' if step else ''}.", flush=True)
    if getattr(model, "video_expert", None) is not None:
        from mobridge.models.wan22.lora import merge_video_lora

        merge_video_lora(model.video_expert)
    return model.eval().requires_grad_(False)


def offload_vfm_encoders(model) -> None:
    """Release frozen VFM encoder backbones from GPU once control latents are extracted."""
    import torch

    raev2 = getattr(model, "raev2", None)
    if raev2 is not None:
        for vfm in raev2.values():
            for attr in ("_teacher", "_encoder", "_vae"):
                if hasattr(vfm, attr) and getattr(vfm, attr) is not None:
                    setattr(vfm, attr, None)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def generate(
    model,
    motion: Clip,
    camera: Clip | None,
    target: Image.Image,
    context: dict,
    *,
    source: str,
    seed: int,
    steps: int,
    guidance: tuple[float, float, float],
    target_view: str = "resize",
    static_camera: bool = False,
    initial_noise=None,
):
    import torch
    from mobridge.data.highres import decoder_rgb_view

    if camera is not None and static_camera:
        raise ValueError("static_camera cannot be combined with a separate camera clip.")
    body_ids = model.cfg.embodiment_source_ids
    if source not in body_ids:
        raise ValueError(f"Choose a supported target embodiment from {list(body_ids)}.")
    if initial_noise is None:
        from mobridge.noise import initial_noise as draw_initial_noise
        initial_noise = draw_initial_noise("default", seed, model.device)
    low = target.resize(CONTROL_SIZE, Image.Resampling.BILINEAR)
    groups = model.extract_latent_groups(source_batch(motion.rgb), featuremask_mode="none", mask_seed=seed)
    if camera is not None:
        other = model.extract_latent_groups(source_batch(camera.rgb), featuremask_mode="none", mask_seed=seed)
        groups = {"motion": groups["motion"], "camera": other["camera"]}
    elif static_camera:
        static_rgb = np.repeat(np.asarray(low)[None], FRAMES, axis=0)
        other = model.extract_latent_groups(source_batch(static_rgb), featuremask_mode="none", mask_seed=seed)
        groups = {"motion": groups["motion"], "camera": other["camera"]}
    if set(groups) != {"motion", "camera"} or any(x.shape != (1, 60, 32) for x in groups.values()):
        raise ValueError("Invalid controller layout; expected two [1,60,32] latent streams.")
    offload_vfm_encoders(model)
    high, _ = decoder_rgb_view([target], mode=target_view)
    condition = dict(
        context,
        obs=torch.from_numpy(np.array(low)).permute(2, 0, 1)[None].float() / 127.5 - 1.0,
        decoder_obs=high,
        proprio=None,
        source=[source],
        embodiment_id=torch.tensor([body_ids[source]]),
    )
    image = model.prepare_inference_image_condition(high)
    result = model.infer_eval_batch(
        condition,
        latent_groups=groups,
        image_condition=image,
        source_frame_times_sec=torch.tensor(motion.times[None], dtype=torch.float32),
        num_inference_steps=steps,
        seed=seed,
        guidance_condition="text",
        guidance_scale=guidance[0],
        motion_guidance_scale=guidance[1],
        camera_guidance_scale=guidance[2],
        predict_action=False,
        predict_camera=False,
        initial_noise=initial_noise,
    )
    frames = result["video"]
    if len(frames) != FRAMES or any(frame.size != OUTPUT_SIZE for frame in frames):
        raise RuntimeError("Decoder did not return 61 RGB frames at 832x480.")
    return frames


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/stage2_61x480.yaml"))
    p.add_argument("--checkpoint", type=Path, help="Trained MoBridge 61-frame 480p weights file.")
    p.add_argument("--motion-source", type=Path, required=True)
    p.add_argument("--camera-source", type=Path, help="Optional aligned camera donor; defaults to --motion-source.")
    p.add_argument(
        "--static-camera",
        action="store_true",
        help="Repeat the target first frame as the camera source (static camera prior, e.g. for stationary robot cameras).",
    )
    p.add_argument("--target-image", type=Path, required=True)
    p.add_argument(
        "--target-embodiment",
        choices=("agibot", "egodex", "egovid", "realsource", "galaxea_r1lite"),
        required=True,
    )
    p.add_argument("--start", type=int, default=0, help="Motion donor start frame ordinal.")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--camera-start", type=int, default=0)
    p.add_argument("--camera-stride", type=int, default=1)
    p.add_argument("--source-fps", type=float, help="Override native timestamps with a shared sampled FPS.")
    p.add_argument("--target-view", choices=("resize", "center_crop"), default="resize")
    text = p.add_mutually_exclusive_group()
    text.add_argument("--prompt", default="")
    text.add_argument("--prompt-file", type=Path)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--noise-backend",
        choices=("default", "native", "cpu"),
        default="default",
        help="Deterministic cross-GPU Philox RNG (default), current-device PyTorch RNG (native), or CPU RNG (cpu).",
    )
    for name in ("text", "motion", "camera"):
        p.add_argument(f"--{name}-cfg", type=float, default=1.0)
    p.add_argument("--output", type=Path, default=Path("outputs/generated.mp4"))
    p.add_argument("--comparison-output", type=Path, help="Optional side-by-side comparison .mp4 path (defaults to <output>_comparison.mp4).")
    p.add_argument("--no-comparison", action="store_true", help="Disable writing the side-by-side comparison video.")
    p.add_argument("--check-inputs", action="store_true", help="Decode and validate inputs on CPU without weights/GPU.")
    args = p.parse_args(argv)
    if not 0 <= args.seed < 2**64:
        p.error("--seed must be an unsigned 64-bit integer")
    if not args.check_inputs and (args.checkpoint is None or not args.checkpoint.is_file()):
        p.error("--checkpoint must point to a trained MoBridge weights file for inference.")
    if args.steps < 1 or not all(
        math.isfinite(v) and v >= 0 for v in (args.text_cfg, args.motion_cfg, args.camera_cfg)
    ):
        p.error("steps must be positive; guidance scales must be nonnegative and finite.")
    if args.camera_source is None and (args.camera_start or args.camera_stride != 1):
        p.error("--camera-start/--camera-stride require --camera-source.")
    if args.static_camera and args.camera_source is not None:
        p.error("--static-camera cannot be combined with --camera-source.")
    if args.output.suffix.lower() != ".mp4":
        p.error("--output must be an .mp4 path.")
    if args.comparison_output is not None and args.comparison_output.suffix.lower() != ".mp4":
        p.error("--comparison-output must be an .mp4 path.")
    return args


def _comparison_path(args) -> Path | None:
    if args.no_comparison:
        return None
    if args.comparison_output is not None:
        return args.comparison_output
    return args.output.with_name(f"{args.output.stem}_comparison.mp4")


def main(argv=None):
    args = parse_args(argv)
    motion, camera, target = read_inputs(args)
    prompt = args.prompt_file.read_text(encoding="utf-8").strip() if args.prompt_file else args.prompt
    comp_path = _comparison_path(args)
    print(
        json.dumps(
            {
                "frames": len(motion.rgb),
                "source_size": list(CONTROL_SIZE),
                "target_input": list(target.size),
                "generated_size": list(OUTPUT_SIZE),
                "noise_backend": args.noise_backend,
                "seed": args.seed,
                "denoising_steps": args.steps,
                "fps": round(motion.fps, 4),
                "camera": "separate" if camera else ("target_first_repeat" if args.static_camera else "motion"),
                "embodiment": args.target_embodiment,
                "output": str(args.output),
                "comparison_output": str(comp_path) if comp_path else None,
                "prompt": prompt,
            },
            indent=2,
        ),
        flush=True,
    )
    if args.check_inputs:
        return
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    if comp_path is not None and comp_path.exists():
        raise FileExistsError(f"Comparison output already exists: {comp_path}")
    import torch
    from omegaconf import OmegaConf
    from mobridge.utils.video_io import save_mp4

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable CUDA GPU is required.")
    recipe = OmegaConf.load(args.config)
    if "paths" in recipe:
        for key in recipe.paths.keys():
            recipe.paths[key] = str(Path(recipe.paths[key]).expanduser().resolve())
    cfg = OmegaConf.to_container(recipe.model, resolve=True)
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    with torch.inference_mode():
        # Fail before allocating the text encoder or 14B backbone on a bad install.
        from mobridge.noise import initial_noise
        draws = initial_noise(args.noise_backend, args.seed, device)
        # Release T5 before allocating the 14B denoiser.
        context = text_features(cfg["wan21_i2v"]["checkpoint_dir"], prompt, device)
        gc.collect()
        torch.cuda.empty_cache()
        model = build_model(cfg, args.checkpoint, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            frames = generate(
                model,
                motion,
                camera,
                target,
                context,
                source=args.target_embodiment,
                seed=args.seed,
                steps=args.steps,
                guidance=(args.text_cfg, args.motion_cfg, args.camera_cfg),
                target_view=args.target_view,
                static_camera=args.static_camera,
                initial_noise=draws,
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        candidate = Path(temporary) / "generated.mp4"
        save_mp4(frames, str(candidate), fps=motion.fps)
        os.link(candidate, args.output)
    print(args.output.resolve())
    if comp_path is not None:
        comp_frames = build_comparison_frames(frames, motion, camera, static_camera=args.static_camera)
        comp_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=comp_path.parent) as temporary:
            candidate = Path(temporary) / "comparison.mp4"
            save_mp4(comp_frames, str(candidate), fps=motion.fps)
            os.link(candidate, comp_path)
        print(comp_path.resolve())
