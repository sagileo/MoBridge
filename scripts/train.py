#!/usr/bin/env python3
"""Train MoBridge (Stage 1: 13f 256p, or Stage 2: 61f 480p)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "stage2_61x480.yaml"


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Training YAML (stage1_13x256.yaml or stage2_61x480.yaml)")
    p.add_argument("--output-dir", type=Path, help="Output directory (must be shared across nodes)")
    init = p.add_mutually_exclusive_group()
    init.add_argument("--init-weights", type=Path, help="Portable MoBridge weights for warm start (fresh optimizer/schedule)")
    init.add_argument("--resume", type=Path, help="Full-state checkpoints/state/step_NNNNNN directory from the same run")
    p.add_argument("--max-steps", type=int, help="Override total optimizer updates")
    p.add_argument("--batch-size", type=int, help="Override per-GPU microbatch size")
    p.add_argument("--grad-accum", type=int, help="Override gradient accumulation steps")
    checks = p.add_mutually_exclusive_group()
    checks.add_argument("--check-config", action="store_true", help="Validate configuration only (no data or GPU required)")
    checks.add_argument("--check-data", action="store_true", help="Check train/val manifests, label archives, opening targets, video paths, stats and Wan asset headers on CPU (no video decoding)")
    return p.parse_args(argv)


def load_config(args):
    cfg = OmegaConf.load(args.config)
    for key, value in cfg.paths.items():
        cfg.paths[key] = str(Path(value).expanduser().resolve())
    if args.output_dir:
        cfg.output_dir = str(args.output_dir)
    cfg.output_dir = str(Path(cfg.output_dir).expanduser().resolve())
    if args.max_steps is not None:
        cfg.max_steps = int(args.max_steps)
    if args.batch_size is not None:
        cfg.batch_size = int(args.batch_size)
    if args.grad_accum is not None:
        cfg.gradient_accumulation_steps = int(args.grad_accum)
    cfg.resume = str(args.resume.expanduser().resolve()) if args.resume else None
    cfg.init_weights = str(args.init_weights.expanduser().resolve()) if args.init_weights else None
    OmegaConf.resolve(cfg)

    from mobridge.training.phase import validate_and_bind_phase
    world = int(os.environ.get("WORLD_SIZE", "1"))
    stage = validate_and_bind_phase(cfg, world)
    return cfg, stage


def main(argv=None):
    args = arguments(argv)
    cfg, stage = load_config(args)
    is_stage2 = stage == "stage2_61x480"
    if args.check_config:
        print(
            json.dumps(
                {
                    "stage": stage,
                    "frames": 61 if is_stage2 else 13,
                    "encoder_wh": [320, 256],
                    "decoder_wh": [832, 480] if is_stage2 else [320, 256],
                    "use_captions": float(cfg.model.stage1_text_dropout_prob) < 1.0,
                    "local_batch": int(cfg.batch_size),
                    "accumulation": int(cfg.gradient_accumulation_steps),
                    "max_steps": int(cfg.max_steps),
                    "learning_rate": float(cfg.learning_rate),
                    "sources": list(cfg.data.enabled_sources),
                },
                indent=2,
            )
        )
        return
    if cfg.init_weights and not Path(cfg.init_weights).is_file():
        raise FileNotFoundError(cfg.init_weights)
    if args.check_data:
        from mobridge.training.trainer import prepare_training_recipe
        from mobridge.utils.wan21_assets import inspect_wan21_assets

        train_ds, val_ds, _ = prepare_training_recipe(cfg)
        audited = {split: {source: ds.check_records() for source, ds in parts.items()}
                   for split, parts in (("train", train_ds.sources), ("val", val_ds.sources))}
        inspect_wan21_assets(cfg.model.wan21_i2v.checkpoint_dir)
        print(
            json.dumps(
                {
                    "stage": stage,
                    "train_clips": len(train_ds),
                    "train_by_source": {s: len(ds) for s, ds in train_ds.sources.items()},
                    "val_by_source": {s: len(ds) for s, ds in val_ds.sources.items()},
                    "data_fingerprint": train_ds.data_fingerprint,
                    "label_audit": audited,
                },
                indent=2,
            )
        )
        return
    if not cfg.resume and (Path(cfg.output_dir) / "config.yaml").exists():
        raise FileExistsError("Output directory already contains a run. Choose a new --output-dir or pass --resume.")
    if os.environ.get("ACCELERATE_USE_DEEPSPEED", "").lower() != "true":
        raise RuntimeError("Launch training via `bash scripts/train.sh ...` to enable DeepSpeed ZeRO-1.")
    from mobridge.training.trainer import run_training
    run_training(cfg)


if __name__ == "__main__":
    main()
