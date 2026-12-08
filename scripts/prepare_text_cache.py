#!/usr/bin/env python3
"""Precompute UMT5 text embeddings for Stage 2 captions into the configured cache."""
from __future__ import annotations

import argparse
from pathlib import Path

from omegaconf import OmegaConf
import torch

from mobridge.training.online_text_cache import OnlineTextEmbeddingCache
from mobridge.data.dataset import _read_jsonl, stage2_caption


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/stage2_61x480.yaml"))
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    cfg = OmegaConf.load(args.config)
    for key, value in cfg.paths.items():
        cfg.paths[key] = str(Path(value).expanduser().resolve())
    OmegaConf.resolve(cfg)

    prompts = {""}
    if int(cfg.model.action_horizon) == 60:
        for manifest_key in ("train_manifest", "val_manifest"):
            path = Path(cfg.data[manifest_key])
            for record in _read_jsonl(path):
                if record["source"] in cfg.data.enabled_sources:
                    prompts.add(stage2_caption(record, location=f"{path}:{record['id']}"))

    cache_cfg = dict(OmegaConf.to_container(cfg.data.online_text_embedding_cache, resolve=True))
    cache_cfg["precomputed_only"] = False
    cache_cfg["offload_encoder"] = False
    cache_cfg["batch_size"] = int(args.batch_size)
    cache = OnlineTextEmbeddingCache(cache_cfg, device=args.device)
    try:
        cache.resolve([""], allow_empty=True)
        non_empty = sorted(p for p in prompts if p)
        for i in range(0, len(non_empty), args.batch_size):
            cache.resolve(non_empty[i : i + args.batch_size])
        print(f"Cached {len(prompts)} unique prompts into {cache.cache_dir} (hits={cache.cache_hits}, encoded={cache.cache_misses}).")
    finally:
        cache.close()


if __name__ == "__main__":
    main()
