"""Batch collation and pinned uint8 video transport for MoBridge DataLoaders."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import default_collate


def collate_batch(samples: list[dict]) -> dict:
    """Collate sample dicts while keeping uint8 RGB & CPU featuremask geometry out of /dev/shm."""
    if any(sample.get("_video_uint8_transport", False) for sample in samples):
        if not all(sample.get("_video_uint8_transport", False) for sample in samples):
            raise ValueError("Cannot mix uint8 video transport and normalized video within a microbatch")
        has_decoder = [("decoder_obs" in sample, "decoder_future_obs" in sample) for sample in samples]
        if any(a or b for a, b in has_decoder) and not all(a and b for a, b in has_decoder):
            raise ValueError("High-res decoder views must cover the complete microbatch")
        video_keys = ("obs", "future_obs") + (("decoder_obs", "decoder_future_obs") if has_decoder[0][0] else ())
        videos = {}
        for key in video_keys:
            arrays = [np.asarray(sample[key]) for sample in samples]
            if any(array.dtype != np.uint8 for array in arrays):
                raise ValueError(f"uint8 video transport requires uint8 RGB for {key}")
            videos[key] = np.stack(arrays)
        stripped = [
            {k: v for k, v in sample.items() if k not in {*video_keys, "_video_uint8_transport"}}
            for sample in samples
        ]
        batch = collate_batch(stripped)
        batch.update(videos)
        batch["_video_uint8_transport"] = True
        return batch

    cpu_mask_keys = {
        k
        for k in ("body_mask", "hand_mask", "tcp_center_uv", "tcp_center_valid", "opening_m", "opening_valid", "opening_confidence")
        if any(k in sample for sample in samples)
    }
    has_geom = any("_featuremask_geometry" in sample for sample in samples)
    ignored = {"_featuremask_geometry", "_record_id", "_episode_key"} | cpu_mask_keys
    batch = default_collate([{k: v for k, v in sample.items() if k not in ignored} for sample in samples])
    for key in cpu_mask_keys:
        if all(key in sample for sample in samples):
            batch[key] = np.stack([np.asarray(sample[key]) for sample in samples])
    if has_geom:
        if not all("_featuremask_geometry" in sample for sample in samples):
            raise ValueError("Featuremask geometry must cover the complete microbatch")
        geometries = [sample["_featuremask_geometry"] for sample in samples]
        first = geometries[0]
        if any(set(g) != set(first) or not np.array_equal(g["parameters"], first["parameters"]) for g in geometries):
            raise ValueError("Inconsistent featuremask geometry within microbatch")
        batch["_featuremask_geometry"] = {
            key: (value if key == "parameters" else np.concatenate([g[key] for g in geometries], axis=0))
            for key, value in first.items()
        }
    return batch


def restore_uint8_video_batch(batch: dict, *, device: torch.device | str | None = None) -> dict:
    """Copy uint8 RGB arrays to device and normalize to [-1, 1] float32."""
    if not batch.get("_video_uint8_transport", False):
        return batch
    destination = torch.device("cpu" if device is None else device)
    video_shapes = (("obs", 4), ("future_obs", 5))
    if ("decoder_obs" in batch) != ("decoder_future_obs" in batch):
        raise ValueError("Both decoder_obs and decoder_future_obs are required")
    if "decoder_obs" in batch:
        video_shapes += (("decoder_obs", 4), ("decoder_future_obs", 5))
    for key, ndim in video_shapes:
        value = batch[key]
        if not isinstance(value, np.ndarray) or value.dtype != np.uint8 or value.ndim != ndim:
            raise ValueError(f"Invalid uint8 NumPy video transport for {key}")
        if value.shape[-3] != 3:
            raise ValueError(f"Expected RGB channel axis for {key}")
    result = dict(batch)
    for key, _ in video_shapes:
        pixels = torch.from_numpy(batch[key])
        if destination.type == "cuda":
            pixels = pixels.pin_memory()
        pixels = pixels.to(device=destination, non_blocking=destination.type == "cuda")
        result[key] = pixels.float().div_(127.5).sub_(1.0)
    result.pop("_video_uint8_transport")
    return result
