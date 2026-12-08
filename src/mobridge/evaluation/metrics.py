"""Self-reconstruction video, TCP, MANO, and camera evaluation utilities."""
from __future__ import annotations

import json
import math
from pathlib import Path
import uuid

import numpy as np
from PIL import Image, ImageDraw
import torch

from mobridge.core.shared_tcp_hand import HUMAN_SOURCES, TCP_DIMS
from mobridge.utils.video_io import save_mp4
from mobridge.utils.video_metrics import pil_frames_to_video_tensor, video_psnr, video_ssim


def atomic_json(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def fixed_eval_ordinals(source_index: int, count: int, rank: int, world: int) -> list[int]:
    return [i for i in range(count) if (source_index * count + i) % world == rank]


def batch_gt_video_tensor(batch: dict) -> torch.Tensor:
    obs_key = "decoder_obs" if "decoder_obs" in batch else "obs"
    future_key = "decoder_future_obs" if "decoder_future_obs" in batch else "future_obs"
    obs = batch[obs_key][0].detach().float().cpu()
    future = batch[future_key][0].detach().float().cpu()
    video = torch.cat([obs.unsqueeze(0), future], dim=0)  # [T, C, H, W]
    if video.min() < 0.0:
        video = (video + 1.0) * 0.5
    return video.clamp(0.0, 1.0).permute(1, 0, 2, 3).contiguous()  # [C, T, H, W]


def tensor_frame_to_pil(frame_chw: torch.Tensor) -> Image.Image:
    arr = (frame_chw.detach().float().cpu().clamp(0.0, 1.0) * 255.0).round().byte().permute(1, 2, 0).numpy()
    return Image.fromarray(arr, mode="RGB")


def masked_errors(pred, target, valid) -> dict:
    pred = torch.as_tensor(pred).float()
    target = torch.as_tensor(target).float()
    valid = torch.as_tensor(valid).bool()
    if pred.shape != target.shape or valid.shape != target.shape:
        raise ValueError("Prediction/target/valid shapes must agree")
    if not valid.any():
        return {"l1": None, "mse": None, "valid_values": 0}
    delta = (pred - target)[valid]
    if not torch.isfinite(delta).all():
        raise ValueError("Nonfinite prediction on a valid coordinate")
    return {"l1": delta.abs().mean().item(), "mse": delta.square().mean().item(), "valid_values": int(valid.sum())}


def rotation_degrees(pred, target, valid) -> float | None:
    def matrix(x):
        a, b = x[..., :3], x[..., 3:]
        x0 = torch.nn.functional.normalize(a, dim=-1)
        b = b - (x0 * b).sum(-1, keepdim=True) * x0
        good = (a.norm(dim=-1) > 1e-6) & (b.norm(dim=-1) > 1e-6)
        x1 = torch.nn.functional.normalize(b, dim=-1)
        return torch.stack([x0, x1, torch.cross(x0, x1, dim=-1)], -1), good

    p, pg = matrix(torch.as_tensor(pred).float())
    g, gg = matrix(torch.as_tensor(target).float())
    mask = torch.as_tensor(valid).bool().all(-1) & gg
    if not mask.any():
        return None
    cos = ((p * g).sum((-1, -2)) - 1.0) / 2.0
    degrees = torch.rad2deg(torch.acos(cos.clamp(-1.0, 1.0)))
    return torch.where(pg, degrees, torch.full_like(degrees, 180.0))[mask].mean().item()


def physical_metrics(pred: dict, batch: dict, normalizers: dict) -> tuple[dict, dict]:
    pn = torch.as_tensor(pred["action_normalized"]).detach().float().cpu()
    target_n = batch["actions"].detach().float().cpu()
    target = batch["actions_raw"].detach().float().cpu()
    valid = batch["action_valid_mask"].detach().bool().cpu()
    raw = torch.as_tensor(normalizers["action"].denormalize(pn)).float().cpu()
    sources = list(batch["source"]) if isinstance(batch["source"], (list, tuple)) else [str(batch["source"])]
    human = torch.tensor([s in HUMAN_SOURCES for s in sources], dtype=torch.bool)

    metrics: dict = {}
    for scale, est, truth in (("normalized", pn, target_n), ("raw", raw, target)):
        metrics.update({f"tcp_{scale}_{k}": v for k, v in masked_errors(
            est[..., list(TCP_DIMS)], truth[..., list(TCP_DIMS)], valid[..., list(TCP_DIMS)]
        ).items()})
    pos = [0, 1, 2, 10, 11, 12]
    metrics.update({f"tcp_position_m_{k}": v for k, v in masked_errors(
        raw[..., pos], target[..., pos], valid[..., pos]
    ).items()})
    metrics["tcp_rotation_deg"] = rotation_degrees(
        torch.stack((raw[..., 3:9], raw[..., 13:19]), -2),
        torch.stack((target[..., 3:9], target[..., 13:19]), -2),
        torch.stack((valid[..., 3:9], valid[..., 13:19]), -2),
    )
    metrics.update({f"robot_opening_m_{k}": v for k, v in masked_errors(
        raw[..., [9, 19]], target[..., [9, 19]], valid[..., [9, 19]] & ~human[:, None, None]
    ).items()})
    metrics.update({f"mano_pca_normalized_{k}": v for k, v in masked_errors(
        pn[..., 20:], target_n[..., 20:], valid[..., 20:] & human[:, None, None]
    ).items()})

    cam_n = torch.as_tensor(pred["camera_normalized"]).detach().float().cpu()
    cam_gt_n = batch["camera"].detach().float().cpu()
    cam_raw = torch.as_tensor(normalizers["camera"].denormalize(cam_n)).float().cpu()
    cam_gt = batch["camera_raw"].detach().float().cpu()
    cam_valid = batch["camera_valid_mask"].detach().bool().cpu()
    metrics.update({f"camera_position_m_{k}": v for k, v in masked_errors(
        cam_raw[..., :3], cam_gt[..., :3], cam_valid[..., :3]
    ).items()})
    metrics["camera_rotation_deg"] = rotation_degrees(cam_raw[..., 3:9], cam_gt[..., 3:9], cam_valid[..., 3:9])

    trace = {
        "action_pred_raw": raw.numpy(),
        "action_gt_raw": target.numpy(),
        "action_valid": valid.numpy(),
        "camera_pred_raw": cam_raw.numpy(),
        "camera_gt_raw": cam_gt.numpy(),
        "camera_valid": cam_valid.numpy(),
    }
    return metrics, trace


def summarize(records: list[dict]) -> dict:
    summary = {}
    keys = sorted({k for r in records for k in r})
    for key in keys:
        vals = [r[key] for r in records if isinstance(r.get(key), (int, float)) and not isinstance(r.get(key), bool) and math.isfinite(r[key])]
        if vals:
            summary[key] = float(np.mean(vals))
    return summary


@torch.no_grad()
def evaluate_sample(
    model,
    batch: dict,
    normalizers: dict,
    *,
    steps: int = 10,
    seed: int = 42,
    output: Path | None = None,
    name: str = "sample",
    save_video: bool = False,
    latent_groups=None,
    text_cfg: float = 1.0,
    source_frame_times_sec=None,
    image_condition=None,
) -> dict:
    extra: dict = {}
    if text_cfg != 1.0:
        extra.update(guidance_scale=float(text_cfg), guidance_condition="text")
    if source_frame_times_sec is not None:
        extra["source_frame_times_sec"] = source_frame_times_sec
    if image_condition is not None:
        extra["image_condition"] = image_condition
    if latent_groups is not None:
        extra["latent_groups"] = latent_groups

    pred = model.infer_eval_batch(batch, num_inference_steps=steps, seed=seed, **extra)
    metrics, _ = physical_metrics(pred, batch, normalizers)
    gt = batch_gt_video_tensor(batch)
    pv = pil_frames_to_video_tensor(pred["video"])
    if pv.shape != gt.shape:
        raise ValueError(f"Generated/GT video mismatch: {pv.shape} != {gt.shape}")
    valid_video = ~batch["image_is_pad"][0, 1:].cpu().bool()
    metrics["video_psnr"] = video_psnr(pv[:, 1:][:, valid_video], gt[:, 1:][:, valid_video]) if valid_video.any() else None
    metrics["video_ssim"] = video_ssim(pv[:, 1:][:, valid_video], gt[:, 1:][:, valid_video]) if valid_video.any() else None

    if output is not None:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output / f"{name}_metrics.json", metrics)
        if save_video:
            frames = []
            for t, frame in enumerate(pred["video"]):
                gt_frame = tensor_frame_to_pil(gt[:, t])
                canvas = Image.new("RGB", (frame.width * 2, frame.height + 28))
                canvas.paste(gt_frame, (0, 28))
                canvas.paste(frame, (frame.width, 28))
                ImageDraw.Draw(canvas).text((4, 6), f"GT | Reconstruction (t={t})", fill="white")
                frames.append(canvas)
            fps = float(pred.get("video_fps", [30.0])[0])
            save_mp4(frames, str(output / f"{name}.mp4"), fps=fps)
    return metrics
