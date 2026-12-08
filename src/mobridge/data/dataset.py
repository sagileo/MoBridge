"""Unified MoBridge episode dataset format for Stage 1 (13f 256p) and Stage 2 (61f 480p).

Expected directory layout:
    <data_root>/
      stats.json          # Shared q01/q99 affine normalization & per-source opening bounds
      train.jsonl         # One JSON record per training clip
      val.jsonl           # One JSON record per validation clip
      videos/...          # Original RGB videos (.mp4)
      labels/...          # Per-clip label archives (.npz)
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from mobridge.core.shared_tcp_hand import HUMAN_SOURCES, ROBOT_SOURCES
from mobridge.core.shared_tcp_mano import ACTION_DIM, PROPRIO_DIM
from mobridge.data.highres import (
    DECODER_HW,
    ENCODER_HW,
    choose_train_mode,
    decoder_rgb_view,
)

ALL_SOURCES = HUMAN_SOURCES | ROBOT_SOURCES
CAMERA_DIM = 9
_REQUIRED_LABELS = {"actions_raw", "action_valid_mask", "proprio_raw", "proprio_mask",
                    "camera_raw", "camera_valid_mask", "frame_times_sec", "body_mask",
                    "hand_mask", "tcp_center_uv", "tcp_center_valid"}


def stage2_caption(record: dict, *, location: str) -> str:
    """Identical validation and cache key for training, validation and T5 preparation."""
    prompt = record.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"{location}: Stage 2 requires a non-blank string 'prompt' "
                         "(text dropout is applied by the model, not by the manifest)")
    return prompt.strip()


def _opening(labels, *, source: str, location: str, frames: int):
    # Use the archive's directory, not 'key in NpzFile', to avoid extra decompressions.
    keys = set(labels.files) if isinstance(labels, np.lib.npyio.NpzFile) else labels.keys()
    if source in HUMAN_SOURCES:
        missing = {"opening_m", "opening_valid"} - keys
        if missing:
            raise ValueError(f"{location}: {source} requires explicit fitted-hand opening_m and "
                             f"opening_valid (missing {sorted(missing)}); slots 9/19 are structural padding")

    def field(name, kind):
        a = np.asarray(labels[name])
        if a.ndim != 2 or a.shape[1] != 2 or a.shape[0] < frames or a.dtype.kind != kind:
            dtype = "boolean" if kind == "b" else "floating point"
            raise ValueError(f"{location}: {name} must be {dtype} [>={frames},2], got {a.dtype} {a.shape}")
        return a[:frames]

    if "opening_m" in keys:
        width = field("opening_m", "f").astype(np.float32, copy=False)
        valid = field("opening_valid", "b") if "opening_valid" in keys else (np.isfinite(width) & (width >= 0))
        conf = field("opening_confidence", "f") if "opening_confidence" in keys else valid.astype(np.float32)
    else:
        # Robot-only fallback: these channels must already express the opening in meters.
        if "opening_valid" in keys or "opening_confidence" in keys:
            raise ValueError(f"{location}: explicit opening masks/confidences require opening_m")

        def from_grip_channels(pkey, akey):
            p, a = np.asarray(labels[pkey]), np.asarray(labels[akey])
            if p.shape != (1, PROPRIO_DIM) or a.ndim != 2 or a.shape[0] < frames - 1 or a.shape[1] != ACTION_DIM:
                raise ValueError(f"{location}: invalid {pkey}/{akey} shape for metric gripper fallback")
            return np.concatenate((p[:, [9, 19]], a[:frames-1, [9, 19]]))

        width = from_grip_channels("proprio_raw", "actions_raw").astype(np.float32)
        valid = from_grip_channels("proprio_mask", "action_valid_mask").astype(bool)
        conf = valid.astype(np.float32)
        if "proprio_confidence" in keys:
            conf[:1] = np.asarray(labels["proprio_confidence"])[:, [9, 19]]
        if "action_confidence" in keys:
            conf[1:] = np.asarray(labels["action_confidence"])[:frames-1, [9, 19]]

    if np.any(valid & (~np.isfinite(width) | (width < 0))):
        raise ValueError(f"{location}: opening_m on valid frames must be finite and nonnegative (meters)")
    if np.any(valid & (~np.isfinite(conf) | (conf < 0) | (conf > 1))):
        raise ValueError(f"{location}: opening confidence on valid frames must be finite and in [0,1]")
    # Missing sides, occlusions and even entirely unannotated hands are allowed; never use
    # NaN sentinels as motion targets or confidence weights. Valid zero is a closed grasp.
    return np.where(valid, width, 0).astype(np.float32), valid.copy(), np.where(valid, conf, 0).astype(np.float32)


def digest(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class AffineNormalizer:
    """Per-channel q01/q99 affine map to [-1, 1] with optional passthrough indices."""

    def __init__(self, spec: dict[str, Any], width: int):
        self.width = int(width)
        self.low = np.asarray(spec["q01"], dtype=np.float32)
        self.high = np.asarray(spec["q99"], dtype=np.float32)
        self.passthrough = np.asarray(spec.get("passthrough", []), dtype=np.int64)
        if (
            self.low.shape != (self.width,)
            or self.high.shape != (self.width,)
            or not np.isfinite(self.low).all()
            or not np.isfinite(self.high).all()
            or np.any(self.high <= self.low)
        ):
            raise ValueError(f"Invalid affine normalization bounds for width={self.width}")

    def normalize(self, values, valid=None):
        x = np.asarray(values, dtype=np.float32)
        out = 2.0 * (x - self.low) / (self.high - self.low) - 1.0
        if len(self.passthrough):
            out[..., self.passthrough] = x[..., self.passthrough]
        if valid is not None:
            out = np.where(valid, out, 0.0)
        return out.astype(np.float32)

    def denormalize(self, values):
        if torch.is_tensor(values):
            low = torch.as_tensor(self.low, device=values.device, dtype=values.dtype)
            high = torch.as_tensor(self.high, device=values.device, dtype=values.dtype)
            out = (values + 1.0) * 0.5 * (high - low) + low
            if len(self.passthrough):
                idx = self.passthrough.tolist()
                out[..., idx] = values[..., idx]
            return out
        x = np.asarray(values, dtype=np.float32)
        out = (x + 1.0) * 0.5 * (self.high - self.low) + self.low
        if len(self.passthrough):
            out[..., self.passthrough] = x[..., self.passthrough]
        return out


def load_stats(path: str | Path) -> dict[str, Any]:
    stats_path = Path(path)
    if not stats_path.is_file():
        raise FileNotFoundError(f"Missing dataset stats file: {stats_path}")
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    for key, width in (("action", ACTION_DIM), ("proprio", PROPRIO_DIM), ("camera", CAMERA_DIM)):
        if key not in stats:
            raise ValueError(f"stats.json missing required '{key}' bounds")
        AffineNormalizer(stats[key], width)
    return stats


def _resolve_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (root / path)


def _decode_video_frames(
    video_path: Path,
    *,
    start_frame: int,
    frame_stride: int,
    num_frames: int,
) -> list[Image.Image]:
    """Decode `num_frames` native RGB PIL frames at ordinals start + k * stride."""
    import av

    if start_frame < 0 or frame_stride < 1 or num_frames < 1:
        raise ValueError("Invalid video sampling parameters")
    needed_last = start_frame + (num_frames - 1) * frame_stride
    frames: list[Image.Image] = []
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        for ordinal, frame in enumerate(container.decode(stream)):
            if ordinal < start_frame:
                continue
            if (ordinal - start_frame) % frame_stride == 0:
                frames.append(frame.to_image().convert("RGB"))
                if len(frames) == num_frames:
                    break
            if ordinal >= needed_last:
                break
    if len(frames) != num_frames:
        raise ValueError(
            f"{video_path}: expected {num_frames} frames (start={start_frame}, stride={frame_stride}), "
            f"got {len(frames)}"
        )
    return frames


def _as_uint8_chw(frames: list[Image.Image], size_hw: tuple[int, int]) -> np.ndarray:
    h, w = size_hw
    out = np.empty((len(frames), 3, h, w), dtype=np.uint8)
    for i, frame in enumerate(frames):
        resized = frame if frame.size == (w, h) else frame.resize((w, h), Image.Resampling.BILINEAR)
        out[i] = np.asarray(resized, dtype=np.uint8).transpose(2, 0, 1)
    return out


class MoBridgeSourceDataset(Dataset):
    """Per-source reader for the unified MoBridge clip format."""

    def __init__(
        self,
        root: str | Path,
        records: list[dict[str, Any]],
        *,
        source: str,
        split: str,
        stats: dict[str, Any],
        action_horizon: int,
        highres: bool = False,
        seed: int = 42,
        video_uint8_transport: bool = False,
        featuremask_geometry_options: dict[str, Any] | None = None,
        use_captions: bool = True,
        mano_model_dir: str | None = None,
        mano_smplx_package: str | None = None,
    ):
        if source not in ALL_SOURCES:
            raise ValueError(f"Unsupported source {source!r}; expected one of {ALL_SOURCES}")
        if action_horizon not in (12, 60):
            raise ValueError(f"Expected action_horizon 12 (Stage 1) or 60 (Stage 2), got {action_horizon}")
        self.root = Path(root)
        self.records = list(records)
        self.source = str(source)
        self.split = str(split)
        self.stats = stats
        self.action_horizon = int(action_horizon)
        self.num_frames = self.action_horizon + 1
        self.action_video_freq_ratio = 1
        self.clip_start_stride = 1
        self.highres = bool(highres)
        self.seed = int(seed)
        self.video_uint8_transport = bool(video_uint8_transport)
        self.featuremask_geometry_options = dict(featuremask_geometry_options or {}) or None
        self.use_captions = bool(use_captions)
        if self.use_captions:
            for record in self.records:
                stage2_caption(record, location=f"{split}/{source}/{record['id']}")
        self.mano_model_dir = mano_model_dir
        self.mano_smplx_package = mano_smplx_package

        self.action_normalizer = AffineNormalizer(stats["action"], ACTION_DIM)
        self.proprio_normalizer = AffineNormalizer(stats["proprio"], PROPRIO_DIM)
        self.camera_normalizer = AffineNormalizer(stats["camera"], CAMERA_DIM)
        self.normalizers = {
            self.source: {
                "action": self.action_normalizer,
                "proprio": self.proprio_normalizer,
                "camera": self.camera_normalizer,
            }
        }
        self.data_fingerprint = digest({
            "source": self.source,
            "split": self.split,
            "action_horizon": self.action_horizon,
            "highres": self.highres,
            "count": len(self.records),
            "ids": [r["id"] for r in self.records],
        })

    def __len__(self) -> int:
        return len(self.records)

    def _load_labels(self, record: dict[str, Any]) -> dict[str, np.ndarray]:
        path = _resolve_path(self.root, record["labels"])
        with np.load(path, allow_pickle=False) as archive:
            return {k: archive[k] for k in archive.files}

    def check_records(self) -> dict[str, int]:
        """Read every small opening payload; do not decode RGB or inflate spatial masks."""
        valid_slots = 0
        for record in self.records:
            location = f"{self.split}/{self.source}/{record['id']}"
            video = _resolve_path(self.root, record["video"])
            if not video.is_file():
                raise FileNotFoundError(f"{location}: missing video: {video}")
            path = _resolve_path(self.root, record["labels"])
            if not path.is_file():
                raise FileNotFoundError(f"{location}: missing labels: {path}")
            with np.load(path, allow_pickle=False) as archive:
                missing = _REQUIRED_LABELS - set(archive.files)
                if missing:
                    raise ValueError(f"{location}: {path} missing required labels {sorted(missing)}")
                _, valid, _ = _opening(archive, source=self.source, location=location, frames=self.num_frames)
                valid_slots += int(valid.sum())
        return {"clips": len(self.records), "valid_openings": valid_slots,
                "total_openings": len(self.records) * self.num_frames * 2}

    def get_sample(self, index: int, *, include_highres: bool | None = None, eval_mode: str = "resize") -> dict[str, Any]:
        if not 0 <= index < len(self.records):
            raise IndexError(index)
        record = self.records[index]
        horizon = self.action_horizon
        num_frames = self.num_frames
        want_highres = self.highres if include_highres is None else bool(include_highres)

        video_path = _resolve_path(self.root, record["video"])
        start_frame = int(record.get("start_frame", 0))
        frame_stride = int(record.get("frame_stride", 1))
        pil_frames = _decode_video_frames(
            video_path,
            start_frame=start_frame,
            frame_stride=frame_stride,
            num_frames=num_frames,
        )
        enc_u8 = _as_uint8_chw(pil_frames, ENCODER_HW)

        labels = self._load_labels(record)
        actions_raw = np.asarray(labels["actions_raw"], dtype=np.float32)
        if actions_raw.ndim != 2 or actions_raw.shape[1] != ACTION_DIM or actions_raw.shape[0] < horizon:
            raise ValueError(f"{record['id']}: actions_raw must be [>={horizon},{ACTION_DIM}], got {actions_raw.shape}")
        actions_raw = actions_raw[:horizon].copy()

        action_valid = np.asarray(labels["action_valid_mask"], dtype=bool)[:horizon].copy()
        action_conf = (
            np.asarray(labels["action_confidence"], dtype=np.float32)[:horizon].copy()
            if "action_confidence" in labels
            else action_valid.astype(np.float32)
        )
        actions_norm = self.action_normalizer.normalize(actions_raw, action_valid)

        proprio_raw = np.asarray(labels["proprio_raw"], dtype=np.float32).reshape(1, PROPRIO_DIM).copy()
        proprio_mask = np.asarray(labels["proprio_mask"], dtype=bool).reshape(1, PROPRIO_DIM).copy()
        proprio_conf = (
            np.asarray(labels["proprio_confidence"], dtype=np.float32).reshape(1, PROPRIO_DIM).copy()
            if "proprio_confidence" in labels
            else proprio_mask.astype(np.float32)
        )
        proprio_norm = self.proprio_normalizer.normalize(proprio_raw, proprio_mask)

        camera_raw = np.asarray(labels["camera_raw"], dtype=np.float32)[:horizon].copy()
        if camera_raw.shape != (horizon, CAMERA_DIM):
            raise ValueError(f"{record['id']}: camera_raw must be [{horizon},{CAMERA_DIM}]")
        camera_valid = np.asarray(labels["camera_valid_mask"], dtype=bool)[:horizon].copy()
        camera_norm = self.camera_normalizer.normalize(camera_raw, camera_valid)

        frame_times = np.asarray(labels["frame_times_sec"], dtype=np.float64)[:num_frames].copy()
        if frame_times.shape != (num_frames,) or not np.isfinite(frame_times).all():
            raise ValueError(f"{record['id']}: invalid frame_times_sec")
        frame_times = frame_times - frame_times[0]
        if np.any(np.diff(frame_times) <= 0):
            raise ValueError(f"{record['id']}: frame_times_sec must strictly increase")
        frame_times_valid = (
            np.asarray(labels["frame_times_valid"], dtype=bool)[:num_frames].copy()
            if "frame_times_valid" in labels
            else np.ones(num_frames, dtype=bool)
        )
        fps = float(1.0 / np.median(np.diff(frame_times)))

        body_mask = np.asarray(labels["body_mask"], dtype=bool)[:num_frames].copy()
        hand_mask = np.asarray(labels["hand_mask"], dtype=bool)[:num_frames].copy()
        tcp_uv = np.asarray(labels["tcp_center_uv"], dtype=np.float32)[:num_frames].copy()
        tcp_valid = np.asarray(labels["tcp_center_valid"], dtype=bool)[:num_frames].copy()
        if body_mask.shape != (num_frames, *ENCODER_HW) or hand_mask.shape != (num_frames, *ENCODER_HW):
            raise ValueError(f"{record['id']}: body_mask/hand_mask must be [{num_frames},{ENCODER_HW[0]},{ENCODER_HW[1]}]")
        if tcp_uv.shape != (num_frames, 2, 2) or tcp_valid.shape != (num_frames, 2):
            raise ValueError(f"{record['id']}: tcp_center_uv/valid must be [{num_frames},2,2] / [{num_frames},2]")

        location = f"{self.split}/{self.source}/{record['id']}"
        opening_m, opening_valid, opening_conf = _opening(
            labels, source=self.source, location=location, frames=num_frames)

        image_is_pad = np.zeros(num_frames, dtype=bool)
        action_is_pad = ~action_valid.any(axis=-1)
        action_dim_is_pad = ~action_valid.any(axis=0)
        prompt = stage2_caption(record, location=location) if self.use_captions else ""

        sample: dict[str, Any] = {
            "source": self.source,
            "task_name": str(record.get("task", self.source)),
            "episode_uid": str(record.get("episode_id", record["id"])),
            "frame_index": start_frame,
            "prompt": prompt,
            "actions_raw": torch.from_numpy(actions_raw),
            "actions": torch.from_numpy(actions_norm),
            "action_valid_mask": torch.from_numpy(action_valid),
            "action_confidence": torch.from_numpy(action_conf),
            "action_is_pad": torch.from_numpy(action_is_pad),
            "action_dim_is_pad": torch.from_numpy(action_dim_is_pad),
            "has_action": torch.tensor(bool(action_valid.any()), dtype=torch.bool),
            "proprio_raw": torch.from_numpy(proprio_raw),
            "proprio": torch.from_numpy(proprio_norm),
            "proprio_mask": torch.from_numpy(proprio_mask),
            "proprio_confidence": torch.from_numpy(proprio_conf),
            "camera_raw": torch.from_numpy(camera_raw),
            "camera": torch.from_numpy(camera_norm),
            "camera_valid_mask": torch.from_numpy(camera_valid),
            "image_is_pad": torch.from_numpy(image_is_pad),
            "frame_times_sec": torch.from_numpy(frame_times.astype(np.float32)),
            "frame_times_valid": torch.from_numpy(frame_times_valid),
            "video_fps": fps,
            "body_mask": body_mask,
            "hand_mask": hand_mask,
            "tcp_center_uv": tcp_uv,
            "tcp_center_valid": tcp_valid,
            "opening_m": opening_m,
            "opening_valid": opening_valid,
            "opening_confidence": opening_conf,
            "shared_tcp_mano_protocol": "shared_tcp_mano_pca_fm_v1",
            "mano_state_valid": torch.from_numpy(proprio_raw[0, 100:102] > 0.5),
            "mano_betas": torch.from_numpy(proprio_raw[0, 80:100].reshape(2, 10).copy()),
            "mano_pose0": torch.from_numpy(proprio_raw[0, 20:80].reshape(2, 30).copy()),
            "_record_id": str(record["id"]),
            "_episode_key": f"{self.source}/{record.get('episode_id', record['id'])}",
        }
        if self.video_uint8_transport:
            sample["obs"] = enc_u8[0]
            sample["future_obs"] = enc_u8[1:]
            sample["_video_uint8_transport"] = True
        else:
            enc_f = torch.from_numpy(enc_u8).float().div_(127.5).sub_(1.0)
            sample["obs"] = enc_f[0]
            sample["future_obs"] = enc_f[1:]

        if want_highres:
            mode = choose_train_mode(self.seed, self.source, index) if self.split == "train" else eval_mode
            dec_u8, _ = decoder_rgb_view(pil_frames, mode=mode, size=DECODER_HW)
            sample["decoder_spatial_mode"] = mode
            if self.video_uint8_transport:
                arr = dec_u8.numpy()
                sample["decoder_obs"] = arr[0]
                sample["decoder_future_obs"] = arr[1:]
            else:
                dec_f = dec_u8.float().div_(127.5).sub_(1.0)
                sample["decoder_obs"] = dec_f[0]
                sample["decoder_future_obs"] = dec_f[1:]

        if self.featuremask_geometry_options is not None:
            from mobridge.models.dual_featuremask import prepare_dual_mask_geometry
            sample["_featuremask_geometry"] = prepare_dual_mask_geometry(
                body_mask[None],
                hand_mask[None],
                tcp_uv[None],
                tcp_valid[None],
                image_is_pad=image_is_pad[None],
                **self.featuremask_geometry_options,
            )

        return sample

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.get_sample(index)


class MoBridgeMixtureDataset(Dataset):
    """Concatenation of per-source MoBridge datasets with source indexing."""

    def __init__(self, datasets: list[MoBridgeSourceDataset], stats: dict[str, Any]):
        if not datasets:
            raise ValueError("MoBridgeMixtureDataset requires at least one source dataset")
        self.datasets = tuple(datasets)
        self.sources = {ds.source: ds for ds in self.datasets}
        self.source_names = tuple(ds.source for ds in self.datasets)
        self.dataset_stats = copy.deepcopy(stats)
        self.action_horizon = self.datasets[0].action_horizon
        self.num_frames = self.datasets[0].num_frames
        self.action_video_freq_ratio = 1
        self.clip_start_stride = 1
        self.video_uint8_transport = self.datasets[0].video_uint8_transport
        self.highres = self.datasets[0].highres
        self.offsets = np.cumsum([0] + [len(ds) for ds in self.datasets])
        self.normalizers = {}
        for ds in self.datasets:
            self.normalizers.update(ds.normalizers)
        self.data_fingerprint = digest({ds.source: ds.data_fingerprint for ds in self.datasets})

    def __len__(self) -> int:
        return int(self.offsets[-1])

    def _locate(self, index: int) -> tuple[MoBridgeSourceDataset, int]:
        if not 0 <= index < len(self):
            raise IndexError(index)
        slot = int(np.searchsorted(self.offsets, index, side="right")) - 1
        return self.datasets[slot], int(index - self.offsets[slot])

    def get_sample(self, index: int, *, include_highres: bool | None = None) -> dict[str, Any]:
        part, local = self._locate(index)
        return part.get_sample(local, include_highres=include_highres)

    def __getitem__(self, index: int) -> dict[str, Any]:
        part, local = self._locate(index)
        return part[local]


class ValidationSources:
    """Container mapping source name -> validation dataset."""

    def __init__(self, sources: dict[str, MoBridgeSourceDataset]):
        self.sources = dict(sources)

    def __len__(self) -> int:
        return sum(len(ds) for ds in self.sources.values())


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing split manifest: {path}")
    records = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        text = raw.strip()
        if not text:
            continue
        item = json.loads(text)
        for req in ("id", "source", "video", "labels"):
            if req not in item:
                raise ValueError(f"{path}:{line_no} missing required field '{req}'")
        records.append(item)
    return records


def build_datasets(cfg) -> tuple[MoBridgeMixtureDataset, ValidationSources]:
    """Construct unified train and validation datasets from a MoBridge config."""
    data_cfg = cfg.data
    root = Path(data_cfg.data_root)
    stats = load_stats(data_cfg.get("stats_path") or (root / "stats.json"))
    train_records = _read_jsonl(Path(data_cfg.get("train_manifest") or (root / "train.jsonl")))
    val_records = _read_jsonl(Path(data_cfg.get("val_manifest") or (root / "val.jsonl")))

    enabled_sources = list(data_cfg.enabled_sources)
    action_horizon = int(cfg.model.action_horizon)
    highres = bool((cfg.get("video61_highres") or {}).get("enabled", False))
    use_captions = action_horizon == 60
    video_uint8 = bool(cfg.get("dataloader_video_uint8", False))

    fm_cfg = dict((cfg.model.disentangled_stage1 or {}).get("featuremask") or {})
    dino_size = int((cfg.model.get("vfms") or {}).get("dino_video", {}).get("input_size", 256))
    geom_options = None
    if fm_cfg.get("enabled", False) and fm_cfg.get("mode") == "dual":
        geom_options = {
            "rectangle_fraction": float(fm_cfg.get("rectangle_fraction", 0.3)),
            "sigma": float(fm_cfg.get("sigma", 38.4)),
            "floor": float(fm_cfg.get("floor", 0.2)),
            "block_size": int(fm_cfg.get("block_size", 16)),
            "spatial_sizes": ((16, 20), (32, 40), (dino_size // 16, dino_size // 16)),
        }

    common = dict(
        root=root,
        stats=stats,
        action_horizon=action_horizon,
        highres=highres,
        seed=int(cfg.seed),
        featuremask_geometry_options=geom_options,
        use_captions=use_captions,
        mano_model_dir=data_cfg.get("mano_model_dir"),
        mano_smplx_package=data_cfg.get("mano_smplx_package"),
    )

    train_parts = []
    val_parts: dict[str, MoBridgeSourceDataset] = {}
    for source in enabled_sources:
        tr = [r for r in train_records if r["source"] == source]
        va = [r for r in val_records if r["source"] == source]
        if not tr:
            raise ValueError(f"No training records found for enabled source '{source}' in {root}")
        train_parts.append(
            MoBridgeSourceDataset(records=tr, source=source, split="train", video_uint8_transport=video_uint8, **common)
        )
        if va:
            val_parts[source] = MoBridgeSourceDataset(
                records=va, source=source, split="val", video_uint8_transport=False, **common
            )

    return MoBridgeMixtureDataset(train_parts, stats), ValidationSources(val_parts)
