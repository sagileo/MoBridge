"""Training-time validation for both Stage 1 (13f 256p) and Stage 2 (61f 480p)."""
from __future__ import annotations

from pathlib import Path
import torch

from mobridge.evaluation.metrics import (
    atomic_json,
    evaluate_sample,
    fixed_eval_ordinals,
    summarize,
)


def evaluate_training(trainer, model) -> dict:
    """Evaluate self-reconstruction across all validation sources."""
    if trainer.val_dataset is None or not trainer.val_dataset.sources:
        return {"sources": {}, "global_step": int(trainer.global_step)}

    count = int(trainer.cfg.eval_samples_per_source)
    seed = int(trainer.cfg.eval_seed)
    rank = int(trainer.accelerator.process_index)
    world = int(trainer.accelerator.num_processes)
    horizon = int(model.horizon)
    variant_key = f"self{horizon + 1}_textcfg1"

    local = []
    for source_idx, (source, dataset) in enumerate(trainer.val_dataset.sources.items()):
        n_eval = min(count, len(dataset))
        indices = torch.randint(len(dataset), (n_eval,), generator=torch.Generator().manual_seed(seed)).tolist()
        for ordinal in fixed_eval_ordinals(source_idx, n_eval, rank, world):
            sample = dataset[indices[ordinal]]
            batch = trainer._resolve_text_context(trainer._collate_eval_samples([sample]))
            with trainer.accelerator.autocast():
                mode = "dual" if getattr(model, "featuremask_options", {}).get("mode") == "dual" else "none"
                groups = model.extract_latent_groups(batch, featuremask_mode=mode, mask_seed=seed + ordinal)
                image = model.prepare_inference_image_condition(batch.get("decoder_obs", batch["obs"]))
                folder = Path(trainer.output_dir) / "eval" / f"step_{trainer.global_step:06d}" / source / variant_key
                metrics = evaluate_sample(
                    model,
                    batch,
                    dataset.normalizers[source],
                    steps=int(trainer.eval_num_inference_steps),
                    seed=seed + ordinal,
                    output=folder,
                    name=f"sample_{ordinal:04d}",
                    save_video=ordinal < int(trainer.cfg.eval_videos_per_source),
                    latent_groups=groups,
                    text_cfg=1.0,
                    source_frame_times_sec=batch["frame_times_sec"],
                    image_condition=image,
                )
            local.append({"source": source, "ordinal": ordinal, "index": indices[ordinal], "metrics": metrics})

    gathered = [local]
    if torch.distributed.is_initialized():
        gathered = [None] * world
        torch.distributed.all_gather_object(gathered, local)
    rows = [item for group in gathered for item in group]

    sources_summary = {}
    for source in trainer.val_dataset.sources:
        records = [r["metrics"] for r in rows if r["source"] == source]
        if records:
            sources_summary[f"{source}/{variant_key}"] = {
                **summarize(records),
                "num_samples": len(records),
            }

    result = {
        "sources": sources_summary,
        "seed": seed,
        "global_step": int(trainer.global_step),
    }
    if trainer.accelerator.is_main_process:
        atomic_json(Path(trainer.output_dir) / "eval" / f"step_{trainer.global_step:06d}_metrics.json", result)
    return result
