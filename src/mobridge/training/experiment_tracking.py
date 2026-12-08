"""Optional experiment-tracking backend selection (disabled by default)."""
from __future__ import annotations

import json
from pathlib import Path


def tracking_selection(cfg):
    options = cfg.get("tracking")
    if options is None:
        return "wandb", bool((cfg.get("wandb") or {}).get("enabled", False))
    backend = str(options.get("backend", "wandb")).lower()
    if backend not in {"swanlab", "wandb", "none"}:
        raise ValueError("tracking.backend must be swanlab, wandb, or none")
    return backend, bool(options.get("enabled", False)) and backend != "none"


def swanlab_options(cfg, output_dir):
    options = cfg.get("swanlab") or {}
    legacy = cfg.get("wandb") or {}
    return dict(
        project=options.get("project") or legacy.get("project") or "mobridge",
        workspace=options.get("workspace") or None,
        experiment_name=options.get("name") or legacy.get("name") or Path(output_dir).name,
        group=options.get("group") or None,
        mode=options.get("mode", "online"),
        logdir=str(Path(output_dir) / "swanlog"),
    )


def swanlab_resume_id(cfg, resume):
    if bool((cfg.get("swanlab") or {}).get("new_run_on_resume", False)) or not resume:
        return None
    path = Path(str(resume)).expanduser()
    if not path.is_dir() or not (path / "trainer_state.json").is_file():
        return None
    state = json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
    value = state.get("swanlab_run_id")
    return str(value).strip() if value else None
