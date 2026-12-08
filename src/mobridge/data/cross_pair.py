"""Cross-pair retargeting collators for Stage 1 (in-batch) and Stage 2 (external B->A)."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from mobridge.core.shared_tcp_hand import HUMAN_SOURCES, ROBOT_SOURCES
from mobridge.core.shared_tcp_mano import ACTION_DIM
from mobridge.data.dataset import AffineNormalizer, MoBridgeMixtureDataset, digest
from mobridge.data.grip_dynamics import continuous_remaining_ratio
from mobridge.data.sampling import ManifestSampler

PROTOCOL = "shared_tcp_mano_partial_cross_metric_opening_v1"
HYBRID_PROTOCOL = "shared_tcp_mano_hybrid_reference_cross_v1"
PAYLOAD_KEY = "_cross_pair_payload"
GRIP_DIMS = (9, 19)


def _numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _canonical_opening(width: np.ndarray, source: str, protocol: dict[str, Any]) -> np.ndarray:
    bounds = protocol["opening"][source]
    low = np.asarray(bounds["low_m"], dtype=np.float64)
    high = np.asarray(bounds["high_m"], dtype=np.float64)
    return np.clip((width - low) / (high - low), 0.0, 1.0)


def build_cross_pair_protocol(
    dataset: MoBridgeMixtureDataset,
    *,
    pair_fraction: float = 0.25,
    hybrid_options: dict[str, Any] | None = None,
    mano_model_dir: str | None = None,
    mano_smplx_package: str | None = None,
) -> dict[str, Any]:
    """Build the runtime cross-pair retargeting protocol from dataset stats."""
    fraction = float(pair_fraction)
    if not np.isfinite(fraction) or not 0.0 < fraction <= 1.0:
        raise ValueError("pair_fraction must lie in (0, 1]")

    stats = dataset.dataset_stats
    sources = list(dataset.source_names)
    opening_bounds = stats.get("opening_bounds") or {}
    opening: dict[str, Any] = {}
    for source in sources:
        if source not in opening_bounds:
            raise ValueError(f"stats.json missing opening_bounds for source '{source}'")
        entry = opening_bounds[source]
        low = np.asarray(entry["low_m"], dtype=np.float64)
        high = np.asarray(entry["high_m"], dtype=np.float64)
        if low.shape != (2,) or high.shape != (2,) or not np.isfinite([low, high]).all() or np.any(high <= low):
            raise ValueError(f"Invalid opening_bounds for source '{source}'")
        opening[source] = {"low_m": low.tolist(), "high_m": high.tolist()}

    normalization = copy.deepcopy(stats["action"])
    AffineNormalizer(normalization, ACTION_DIM)

    result: dict[str, Any] = {
        "protocol": PROTOCOL,
        "action_dim": ACTION_DIM,
        "sources": sources,
        "opening": opening,
        "normalization": normalization,
        "pair_fraction": fraction,
        "deadband": 0.02,
        "min_remaining": 0.05,
    }
    if hybrid_options is not None:
        from mobridge.core.shared_tcp_mano_hybrid_cross import HUMAN_RETARGET_PROTOCOL, options_with_defaults
        from mobridge.core.shared_tcp_mano_mcp import TCP_FRAME_PROTOCOL

        result.update(
            protocol=HYBRID_PROTOCOL,
            human_retarget_protocol=HUMAN_RETARGET_PROTOCOL,
            hybrid_options=options_with_defaults(hybrid_options),
            self_data_contract={
                "tcp_frame_protocol": TCP_FRAME_PROTOCOL,
                "mano_model_dir": mano_model_dir,
                "mano_smplx_package": mano_smplx_package,
                "mano_models": None,
            },
        )
    result["fingerprint"] = digest(result)
    return result


def _sample_payload(sample: dict[str, Any], protocol: dict[str, Any]) -> dict[str, Any]:
    width = _numpy(sample["opening_m"]).astype(np.float64)
    valid = _numpy(sample["opening_valid"]).astype(bool)
    conf = _numpy(sample["opening_confidence"]).astype(np.float64)
    grip = _canonical_opening(np.where(valid, width, 0.0), sample["source"], protocol)
    return {
        "grip": np.where(valid, grip, 0.0).astype(np.float64),
        "grip_valid": valid,
        "grip_confidence": np.where(valid, conf, 0.0),
        "episode": str(sample.get("_episode_key", sample.get("episode_uid", ""))),
        "sample_id": str(sample.get("_record_id", sample.get("episode_uid", ""))),
    }


def build_cross_pair_batch(
    samples: list[dict[str, Any]],
    protocol: dict[str, Any],
    *,
    seed: int = 42,
    source_indices: list[int] | np.ndarray | None = None,
    target_indices: list[int] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Construct K retargeted cross-pair action targets from a list of samples."""
    count = len(samples)
    if count == 0:
        raise ValueError("Cannot build cross-pair batch from empty samples")
    payloads = [_sample_payload(s, protocol) for s in samples]
    # Attach temporary payload view for hybrid human retargeting if needed
    enriched_samples = [dict(s, **{PAYLOAD_KEY: p}) for s, p in zip(samples, payloads)]

    identities = [p["sample_id"] for p in payloads]

    def hashed(slot: int, purpose: str) -> int:
        return int(digest({"seed": int(seed), "ids": identities, "slot": int(slot), "purpose": purpose}), 16)

    if source_indices is None:
        size = max(1, int(count * float(protocol["pair_fraction"])))
        indices = np.asarray(sorted(range(count), key=lambda i: hashed(i, "source"))[:size], dtype=np.int64)
    else:
        indices = np.asarray(source_indices, dtype=np.int64)
    if target_indices is None:
        targets_list = []
        for i in indices:
            eligible = [j for j in range(count) if payloads[j]["episode"] != payloads[i]["episode"]]
            targets_list.append(eligible[hashed(int(i), "target") % len(eligible)] if eligible else int(i))
        targets = np.asarray(targets_list, dtype=np.int64)
    else:
        targets = np.asarray(target_indices, dtype=np.int64)

    normalizer = AffineNormalizer(protocol["normalization"], ACTION_DIM)
    rows: list[dict[str, np.ndarray]] = []
    selected: list[bool] = []

    for i, j in zip(indices, targets):
        source = enriched_samples[int(i)]
        target = enriched_samples[int(j)]
        ap, bp = payloads[int(i)], payloads[int(j)]
        chosen = ap["episode"] != bp["episode"]
        selected.append(chosen)

        source_raw = _numpy(source["actions_raw"]).astype(np.float32)
        horizon = len(source_raw)
        action = np.zeros_like(source_raw, dtype=np.float32)
        valid = np.zeros_like(source_raw, dtype=bool)
        confidence = np.zeros_like(source_raw, dtype=np.float32)

        am = _numpy(source["action_valid_mask"]).astype(bool)
        ac = _numpy(source.get("action_confidence", am)).astype(np.float32)
        bm = _numpy(target["proprio_mask"])[0].astype(bool)
        bc = _numpy(target.get("proprio_confidence", target["proprio_mask"]))[0].astype(np.float32)
        times = _numpy(source["frame_times_sec"]).astype(np.float32)
        time_valid = _numpy(source["frame_times_valid"]).astype(bool)
        usable_time = np.logical_and.accumulate(time_valid)

        for block in (slice(0, 9), slice(10, 19)):
            action[:, block] = source_raw[:, block]
            valid[:, block] = am[:, block] & bm[None, block] & usable_time[1:, None] & chosen
            confidence[:, block] = np.minimum(ac[:, block], bc[None, block])

        if target["source"] in ROBOT_SOURCES and chosen:
            target_clock_valid = bool(_numpy(target["frame_times_valid"])[0])
            mapped = continuous_remaining_ratio(
                ap["grip"],
                np.asarray(ap["grip_valid"]) & usable_time[:, None],
                bp["grip"][0],
                target_initial_valid=np.asarray(bp["grip_valid"])[0] & bm[list(GRIP_DIMS)] & target_clock_valid,
                deadband=protocol["deadband"],
                min_remaining=protocol["min_remaining"],
            )
            g, gm = mapped["target_grip"][1:], mapped["valid"][1:]
            bounds = protocol["opening"][target["source"]]
            low = np.asarray(bounds["low_m"], dtype=np.float32)
            high = np.asarray(bounds["high_m"], dtype=np.float32)
            gc = np.minimum(
                np.minimum(ap["grip_confidence"][1:], ap["grip_confidence"][0]),
                np.minimum(bp["grip_confidence"][0], bc[list(GRIP_DIMS)]),
            )
            action[:, GRIP_DIMS] = np.where(gm, low + g * (high - low), 0.0)
            valid[:, GRIP_DIMS] = gm
            confidence[:, GRIP_DIMS] = np.where(gm, gc, 0.0)

        action = np.where(valid, action, 0.0).astype(np.float32)
        confidence = np.where(valid, confidence, 0.0).astype(np.float32)
        rows.append(
            dict(
                actions_raw=action,
                actions=normalizer.normalize(action, valid),
                action_valid_mask=valid,
                action_confidence=confidence,
                action_is_pad=~valid.any(-1),
                action_dim_is_pad=~valid.any(0),
                target_proprio=_numpy(target["proprio"]).copy(),
                target_proprio_raw=_numpy(target["proprio_raw"]).copy(),
                target_proprio_mask=_numpy(target["proprio_mask"]).copy(),
                frame_times_sec=times.copy(),
                frame_times_valid=time_valid.copy(),
            )
        )

    if protocol["protocol"] == HYBRID_PROTOCOL and protocol["self_data_contract"].get("mano_model_dir"):
        from mobridge.core.shared_tcp_mano_hybrid_cross import enrich_hybrid_rows
        enrich_hybrid_rows(enriched_samples, indices, targets, rows, selected, protocol)
        for row in rows:
            valid = row["action_valid_mask"]
            row["actions_raw"] = np.where(valid, row["actions_raw"], 0.0).astype(np.float32)
            row["action_confidence"] = np.where(valid, row["action_confidence"], 0.0).astype(np.float32)
            row["actions"] = normalizer.normalize(row["actions_raw"], valid)
            row["action_is_pad"] = ~valid.any(-1)
            row["action_dim_is_pad"] = ~valid.any(0)

    result = {name: torch.from_numpy(np.stack([row[name] for row in rows])) for name in rows[0]}
    target_sources = [samples[int(j)]["source"] for j in targets]
    result.update(
        source_indices=torch.from_numpy(indices),
        target_indices=torch.from_numpy(targets),
        selected=torch.tensor(selected, dtype=torch.bool),
        source=target_sources,
        target_sources=target_sources,
        source_sources=[samples[int(i)]["source"] for i in indices],
        protocol_fingerprint=protocol["fingerprint"],
        original_batch_size=count,
    )
    return result


@dataclass
class CrossPairCollator:
    """In-microbatch cross-pair collator for Stage 1 (local batch_size > 1)."""

    base_collate: Any
    protocol: dict[str, Any]
    seed: int = 42

    def __call__(self, samples: list[dict[str, Any]]) -> dict[str, Any]:
        pairs = build_cross_pair_batch(samples, self.protocol, seed=self.seed)
        batch = self.base_collate(samples)
        batch["cross_pair"] = pairs
        return batch


class ExternalCrossSampler(ManifestSampler):
    """Pair consecutive rank-local microbatches for Stage 2 (local bs=1, accum=4)."""

    def __iter__(self):
        if self.batch_size != 1 or self.accumulation != 4:
            raise ValueError("External motion B->A pairing requires local batch_size=1 and accumulation=4")
        first = self.resume_batch_offset
        if first % 4:
            raise ValueError("External motion cross resumes only on a full optimizer boundary")
        previous: list[int | None] = [None] * self.num_processes
        for n, a in enumerate(super().__iter__(), start=first * self.num_processes):
            micro, rank = divmod(n, self.num_processes)
            slot = micro % 4
            if slot in (0, 2):
                previous[rank] = a
                yield a, None, slot
            else:
                yield a, previous[rank], slot


class ExternalCrossDataset(Dataset):
    """Decode target A at full 832x480 and donor B at 320x256 only."""

    def __init__(self, base: MoBridgeMixtureDataset):
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, request: tuple[int, int | None, int]):
        a, b, slot = request
        target = self.base.get_sample(a, include_highres=True)
        source = self.base.get_sample(b, include_highres=False) if b is not None else None
        return target, source, slot


_DONOR_KEYS = {
    "obs",
    "future_obs",
    "_video_uint8_transport",
    "image_is_pad",
    "source",
    "body_mask",
    "hand_mask",
    "tcp_center_uv",
    "tcp_center_valid",
    "_featuremask_geometry",
    "frame_times_sec",
    "frame_times_valid",
}


@dataclass
class ExternalCrossCollator:
    """Singleton collator for Stage 2: microsteps 1 and 3 pair donor B onto target A."""

    base_collate: Any
    protocol: dict[str, Any]
    seed: int = 42

    def __call__(self, items):
        if len(items) != 1:
            raise ValueError("ExternalCrossCollator expects local batch_size=1")
        a, b, slot = items[0]
        if slot not in (0, 1, 2, 3) or ((b is not None) != (slot in (1, 3))):
            raise ValueError("External motion schedule must supply donors on slots 1 and 3 only")
        result = self.base_collate([a])
        result["external_motion_cross_slot"] = slot
        if b is not None:
            cross = build_cross_pair_batch(
                [b, a], self.protocol, seed=self.seed, source_indices=[0], target_indices=[1]
            )
            cross["target_indices"].zero_()
            cross["original_batch_size"] = 1
            result["cross_pair"] = cross
            result["motion_donor"] = self.base_collate([{k: b[k] for k in _DONOR_KEYS if k in b}])
        return result
