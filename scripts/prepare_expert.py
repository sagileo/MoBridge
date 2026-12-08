#!/usr/bin/env python3
"""Build the 512-wide latent expert initializer from Wan2.1-I2V-14B on CPU."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from omegaconf import OmegaConf


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/stage1_13x256.yaml"))
    args = p.parse_args()
    cfg = OmegaConf.load(args.config)
    for key, value in cfg.paths.items():
        cfg.paths[key] = str(Path(value).expanduser().resolve())
    OmegaConf.resolve(cfg)

    out = Path(cfg.model.fastwam_initialization.latent_payload)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing initializer: {out}")

    import torch
    from mobridge.models.fastwam_init import build_interpolated_actiondit_payload, load_wan22_video_expert
    from mobridge.utils.wan21_assets import inspect_wan21_assets

    wan_dir = str(Path(cfg.model.wan21_i2v.checkpoint_dir).resolve())
    identity = inspect_wan21_assets(wan_dir)
    init = OmegaConf.to_container(cfg.model.fastwam_initialization, resolve=True)
    backbone = load_wan22_video_expert(
        video_dit_config=dict(init["video_dit_config"], action_dim=cfg.model.action_dim),
        device="cpu",
        torch_dtype=torch.bfloat16,
        model_id=wan_dir,
        tokenizer_model_id=wan_dir,
        redirect_common_files=False,
        skip_dit_load_from_pretrain=False,
    )
    payload = build_interpolated_actiondit_payload(
        video_expert=backbone,
        target_config=dict(init["latent_dit_config"], action_dim=cfg.model.world_latent_dim),
    )
    payload.update(source_identity=identity, task=str(cfg.task_name))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.incomplete")
    try:
        torch.save(payload, tmp)
        os.link(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    print(out.resolve())


if __name__ == "__main__":
    main()
