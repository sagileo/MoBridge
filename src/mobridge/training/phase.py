"""Stage 1 (13f 256p) & Stage 2 (61f 480p) training recipe and resume contracts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from omegaconf import OmegaConf, open_dict

from mobridge.checkpoint import STAGE1, STAGE2, stage_name

SPATIAL_480P = "dualview_832x480_v1"
EXTERNAL_MOTION = "external_motion_b_to_a_v1"


def manifest_identity(data) -> dict:
    """Byte-level identities for the three input files; do not walk video/NPZ payloads."""
    root = Path(data.data_root)
    files = {}
    for key, default in (("train_manifest", "train.jsonl"), ("val_manifest", "val.jsonl"),
                         ("stats_path", "stats.json")):
        path = Path(data.get(key) or (root / default))
        sha = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                sha.update(chunk)
        files[key] = sha.hexdigest()
    return {"protocol": "unified_manifest_sha256_v1", **files}


def require_resume_identity(saved, current, order_fingerprint=None):
    recorded = saved.get("data_identity")
    if not isinstance(recorded, dict) or recorded.get("protocol") != current["protocol"]:
        raise ValueError("State lacks a compatible data identity. Use --init-weights in a fresh output directory.")
    changed = sorted(key for key, value in current.items() if value != recorded.get(key))
    if changed:
        raise ValueError(f"Resume input contents changed: {', '.join(changed)}. "
                         "Restore the exact files or use --init-weights in a fresh output directory.")
    if not saved.get("sample_order_fingerprint") or (
        order_fingerprint is not None and saved["sample_order_fingerprint"] != order_fingerprint
    ):
        raise ValueError("Missing or mismatched checkpoint sample-order identity; "
                         "use --init-weights in a fresh output directory.")


def validate_and_bind_phase(cfg, world_size: int, *, data_identity=None) -> str:
    """Validate Stage 1 or Stage 2 config and bind a deterministic phase fingerprint."""
    stage = stage_name(cfg.model)
    data = cfg.data
    model = cfg.model
    groups = model.disentangled_stage1

    if set(data.source_sampling.weights) != set(data.enabled_sources):
        raise ValueError("Sampler weights and enabled sources disagree")
    if not abs(sum(float(v) for v in data.source_sampling.weights.values()) - 1.0) < 1e-6:
        raise ValueError("Source sampling weights must sum to 1.0")
    if int(cfg.max_steps or 0) < 1:
        raise ValueError("max_steps must be a positive integer")
    if int(cfg.batch_size) < 1 or int(cfg.gradient_accumulation_steps) < 1 or int(world_size) < 1:
        raise ValueError("batch_size, gradient_accumulation_steps, and world_size must be positive")

    if stage == STAGE1:
        if (
            int(model.action_horizon) != 12
            or int(groups.motion_tokens) != 12
            or int(groups.camera_tokens) != 12
            or bool((groups.get("long_sequence") or {}).get("enabled", False))
            or bool((cfg.get("video61_highres") or {}).get("enabled", False))
        ):
            raise ValueError("Stage 1 requires 13 frames (action_horizon=12), 320x256, long_sequence disabled")
        if float(model.stage1_text_dropout_prob) != 1.0:
            raise ValueError("Stage 1 trains without captions (stage1_text_dropout_prob=1.0)")
        if groups.get("reference_cross_pair", {}).get("enabled", False) and int(cfg.batch_size) < 2:
            raise ValueError("Stage 1 in-microbatch reference cross-pair requires batch_size >= 2")
    else:
        seq = groups.long_sequence
        highres = cfg.get("video61_highres") or {}
        if (
            int(model.action_horizon) != 60
            or int(seq.encoder_chunk_horizon) != 12
            or int(seq.num_encoder_chunks) != 5
            or int(seq.generation_horizon) != 60
            or seq.reference_text_policy != "always_empty_v1"
            or seq.highres_spatial_protocol != SPATIAL_480P
            or not highres.get("enabled", False)
            or highres.get("protocol") != SPATIAL_480P
        ):
            raise ValueError("Stage 2 requires 5 x 13 -> 61 frames at 832x480 with dualview_832x480_v1")
        if highres.get("cross_pair_mode") == EXTERNAL_MOTION:
            if int(cfg.batch_size) != 1 or int(cfg.gradient_accumulation_steps) != 4:
                raise ValueError("Stage 2 external B->A cross-pair requires batch_size=1 and gradient_accumulation_steps=4")

    snapshot = OmegaConf.to_container(cfg, resolve=True)
    for key in ("resume", "resume_source_topology", "init_weights", "output_dir", "phase_fingerprint", "data_identity"):
        snapshot.pop(key, None)
    # The runtime derives this from the current data/config; a saved config.yaml
    # may contain it even though the original user-supplied YAML did not.
    reuse = snapshot["model"]["disentangled_stage1"].get("reference_cross_pair")
    if isinstance(reuse, dict):
        reuse.pop("data_contract", None)
    fingerprint = hashlib.sha256(
        json.dumps([stage, snapshot, int(world_size)], sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()
    with open_dict(cfg):
        cfg.phase_fingerprint = fingerprint

    if cfg.get("resume"):
        check_resume(cfg, int(world_size), int(cfg.batch_size), int(cfg.gradient_accumulation_steps),
                     data_identity=data_identity)
    return stage


def check_resume(cfg, world_size: int, batch_size: int, accumulation: int, *, data_identity=None) -> None:
    """Verify full-state resume matches exact run, topology, and step budget."""
    path = Path(str(cfg.resume))
    if path.parent != Path(cfg.output_dir) / "checkpoints" / "state":
        raise ValueError("Resume must point to a checkpoints/state/step_NNNNNN directory inside output_dir")
    state_file = path / "trainer_state.json"
    if not state_file.is_file():
        raise ValueError(f"Incomplete state directory (missing trainer_state.json): {path}")
    saved = json.loads(state_file.read_text(encoding="utf-8"))
    step = int(saved["global_step"])
    max_steps = int(cfg.max_steps)
    if (
        path.name != f"step_{step:06d}"
        or not 0 < step <= max_steps
        or [saved["world_size"], saved["batch_size"], saved["gradient_accumulation_steps"]]
        != [world_size, batch_size, accumulation]
        or int(saved.get("max_steps", -1)) != max_steps
        or saved.get("phase_fingerprint") != cfg.get("phase_fingerprint")
    ):
        raise ValueError(
            "Saved state does not match this run, topology, or step budget; use --init-weights to start a new run."
        )
    required = [path / "scheduler.bin", *[path / f"random_states_{i}.pkl" for i in range(world_size)]]
    model_files = list(path.rglob("*_model_states.pt"))
    optim_files = list(path.rglob("*_optim_states.pt"))
    if (
        not model_files
        or len(optim_files) != world_size
        or not all(p.is_file() and p.stat().st_size for p in [*required, *model_files, *optim_files])
    ):
        raise ValueError("Incomplete full state: missing model, optimizer, scheduler, or per-rank RNG files")
    if "data_identity" not in saved:
        raise ValueError("Legacy state has no train/val/stats identity. Use --init-weights in a fresh output directory.")
    require_resume_identity(saved, data_identity if data_identity is not None else manifest_identity(cfg.data))
