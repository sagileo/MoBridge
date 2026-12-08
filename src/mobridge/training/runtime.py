from __future__ import annotations

import json

import os

from pathlib import Path

import tempfile

from typing import Any

import torch

from omegaconf import DictConfig, OmegaConf, open_dict

from mobridge.utils import misc  # noqa: E402

from mobridge.utils.logging_config import get_logger, setup_logging  # noqa: E402

from mobridge.utils.pytorch_utils import set_global_seed  # noqa: E402

def _save_run_config_atomically(cfg: DictConfig, output_dir: Path) -> None:
    """Publish the resolved run config once, without exposing partial YAML."""

    if int(os.environ.get("RANK", "0")) != 0:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=".config.yaml.",
        suffix=".tmp",
        dir=output_dir,
    )
    os.close(fd)
    temporary_path = Path(temporary_name)
    try:
        OmegaConf.save(config=cfg, f=temporary_path, resolve=True)
        os.replace(temporary_path, output_dir / "config.yaml")
    finally:
        temporary_path.unlink(missing_ok=True)

def _normalize_mixed_precision(mixed_precision: str) -> str:
    if not isinstance(mixed_precision, str):
        raise ValueError(f"`mixed_precision` must be str, got {type(mixed_precision)}")
    key = mixed_precision.strip().lower()
    if key not in {"no", "fp16", "bf16"}:
        raise ValueError(f"Unsupported mixed_precision: {mixed_precision}. Expected one of: ['no', 'fp16', 'bf16'].")
    return key

def _mixed_precision_to_model_dtype(mixed_precision: str) -> torch.dtype:
    precision = _normalize_mixed_precision(mixed_precision)
    if precision == "no":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    return torch.bfloat16

def _resolve_train_device() -> str:
    if not torch.cuda.is_available():
        return "cpu"
    device_count = torch.cuda.device_count()
    if device_count <= 1:
        return "cuda:0"
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if local_rank < 0 or local_rank >= device_count:
        return "cuda:0"
    return f"cuda:{local_rank}"

def _capture_resume_source_topology(cfg: DictConfig) -> None:
    """Capture source-run batch topology before output config.yaml is overwritten."""
    resume = cfg.get("resume")
    if not resume:
        return
    state_dir = Path(str(resume)).expanduser()
    if not state_dir.is_dir():
        return

    trainer_state_path = state_dir / "trainer_state.json"
    trainer_state: dict[str, Any] = {}
    if trainer_state_path.is_file():
        try:
            trainer_state = json.loads(trainer_state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Could not read resume trainer state {trainer_state_path}: {exc}") from exc

    source_config_path = next(
        (
            parent / "config.yaml"
            for parent in (state_dir, *state_dir.parents)
            if (parent / "config.yaml").is_file()
        ),
        None,
    )
    source_config = OmegaConf.load(source_config_path) if source_config_path is not None else None

    def _saved_int(name: str) -> int | None:
        value = trainer_state.get(name)
        if value is None and source_config is not None:
            value = source_config.get(name)
        return None if value is None else int(value)

    world_size = _saved_int("world_size")
    if world_size is None:
        random_state_count = len(list(state_dir.glob("random_states_*.pkl")))
        optimizer_state_count = len(list(state_dir.glob("**/*_optim_states.pt")))
        world_size = random_state_count or optimizer_state_count or None

    topology = {
        "world_size": world_size,
        "batch_size": _saved_int("batch_size"),
        "gradient_accumulation_steps": _saved_int("gradient_accumulation_steps"),
        "global_step": int(trainer_state.get("global_step", 0) or 0),
    }
    batch_topology = {
        key: topology[key]
        for key in ("world_size", "batch_size", "gradient_accumulation_steps")
    }
    if all(value is not None and int(value) > 0 for value in batch_topology.values()):
        topology["global_batch_size"] = (
            int(topology["world_size"])
            * int(topology["batch_size"])
            * int(topology["gradient_accumulation_steps"])
        )
        topology["global_samples_seen"] = int(
            trainer_state.get(
                "global_samples_seen",
                int(topology["global_step"]) * int(topology["global_batch_size"]),
            )
        )
        with open_dict(cfg):
            cfg.resume_source_topology = topology
