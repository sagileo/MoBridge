"""Deterministic balanced multi-source sampling with exact step resume."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from torch.utils.data import Sampler

from mobridge.data.dataset import MoBridgeMixtureDataset, digest


def build_balanced_order(
    dataset: MoBridgeMixtureDataset,
    weights: dict[str, float],
    *,
    seed: int,
    sample_budget: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Create a reproducible interleaved index schedule matching source weights."""
    sources = list(dataset.source_names)
    if set(weights) != set(sources):
        raise ValueError(f"Sampling weights keys {sorted(weights)} must match dataset sources {sorted(sources)}")
    raw_weights = np.asarray([float(weights[s]) for s in sources], dtype=np.float64)
    if not np.isfinite(raw_weights).all() or np.any(raw_weights <= 0):
        raise ValueError("Source sampling weights must be finite and strictly positive")
    probs = raw_weights / raw_weights.sum()
    budget = int(sample_budget)
    if budget < 1:
        raise ValueError("sample_budget must be positive")

    # Allocate exact integer quotas summing to `budget`
    exact = probs * budget
    counts = np.floor(exact).astype(np.int64)
    remainder = budget - int(counts.sum())
    if remainder > 0:
        order = np.argsort(-(exact - counts))
        counts[order[:remainder]] += 1

    rng = np.random.default_rng(int(seed))
    indices_per_source = []
    for slot, (ds, quota) in enumerate(zip(dataset.datasets, counts)):
        n = len(ds)
        offset = int(dataset.offsets[slot])
        chunks = []
        remaining = int(quota)
        while remaining > 0:
            perm = rng.permutation(n) + offset
            take = min(remaining, n)
            chunks.append(perm[:take])
            remaining -= take
        indices_per_source.append(np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int64))

    merged = np.concatenate(indices_per_source)
    rng.shuffle(merged)
    contract = {
        "sources": sources,
        "weights": {s: float(p) for s, p in zip(sources, probs)},
        "sample_budget": budget,
        "sample_counts": {s: int(c) for s, c in zip(sources, counts)},
        "seed": int(seed),
        "data_fingerprint": dataset.data_fingerprint,
    }
    contract["fingerprint"] = digest(contract)
    return merged.astype(np.int64), contract


def save_or_load_order(
    dataset: MoBridgeMixtureDataset,
    path: str | Path,
    weights: dict[str, float],
    *,
    seed: int,
    sample_budget: int,
    data_identity: dict,
) -> tuple[Path, dict[str, Any]]:
    path = Path(path)
    order, contract = build_balanced_order(dataset, weights, seed=seed, sample_budget=sample_budget)
    contract.pop("fingerprint")
    contract.update(protocol="manifest_bound_order_v1", data_identity=data_identity,
                    order_sha256=hashlib.sha256(memoryview(order).cast("B")).hexdigest())
    contract["fingerprint"] = digest(contract)
    receipt = path.with_suffix(".json")
    if path.exists() or receipt.exists():
        if not path.is_file() or not receipt.is_file():
            raise ValueError(f"Incomplete or unbound sample order at {path}; use a fresh output directory")
        if json.loads(receipt.read_text(encoding="utf-8")) != contract:
            raise ValueError(f"Sample order data/recipe identity changed at {receipt}; use a fresh output directory")
        existing = np.load(path, mmap_mode="r", allow_pickle=False)
        if existing.dtype != order.dtype or not np.array_equal(existing, order):
            raise ValueError(f"Sample order values or dtype changed at {path}; refusing reuse")
        return path, contract
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, order, allow_pickle=False)
    tmp.replace(path)
    tmp = receipt.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(contract, sort_keys=True, indent=2), encoding="utf-8")
    tmp.replace(receipt)
    return path, contract


class ManifestSampler(Sampler[int]):
    """Deterministic pre-shuffled index sampler with exact microbatch resume."""

    def __init__(
        self,
        dataset: Any,
        *,
        order_path: str | Path,
        batch_size: int = 1,
        num_processes: int = 1,
        accumulation: int = 1,
    ):
        self.dataset = dataset
        self.order_path = Path(order_path)
        self.batch_size = int(batch_size)
        self.num_processes = int(num_processes)
        self.accumulation = int(accumulation)
        self.epoch = 0
        self.resume_batch_offset = 0
        self._length = int(np.load(self.order_path, mmap_mode="r").shape[0])

    def set_epoch(self, epoch: int) -> None:
        if self.epoch != int(epoch):
            self.resume_batch_offset = 0
        self.epoch = int(epoch)

    def set_resume_offset(self, batch_offset: int) -> None:
        offset = int(batch_offset)
        if not 0 <= offset * self.batch_size * self.num_processes <= self._length:
            raise ValueError("Invalid resume offset for the bound sample order")
        self.resume_batch_offset = offset

    def __len__(self) -> int:
        skip = self.resume_batch_offset * self.batch_size * self.num_processes
        return max(0, self._length - skip)

    def __iter__(self):
        order = np.load(self.order_path, mmap_mode="r")
        skip = self.resume_batch_offset * self.batch_size * self.num_processes
        for idx in order[skip:]:
            yield int(idx)
