"""Small shared configuration helpers for optimizer-step schedules."""
from numbers import Integral


def resolve_warmup_steps(cfg, total_train_steps: int) -> int:
    """An explicit step count takes precedence; absent/null keeps legacy ratios."""
    explicit = cfg.get("lr_warmup_steps")
    if explicit is not None:
        if isinstance(explicit, bool) or not isinstance(explicit, Integral) or explicit < 0:
            raise ValueError("lr_warmup_steps must be a nonnegative integer or null")
        steps = int(explicit)
    else:
        ratio = float(cfg.get("lr_warmup_ratio", 0.05))
        if not 0.0 <= ratio < 1.0:
            raise ValueError(f"lr_warmup_ratio must be in [0, 1), got {ratio}")
        steps = int(total_train_steps * ratio)
    # Same short-run handling as the existing scheduler (e.g. CPU/GPU smoke).
    return min(steps, max(int(total_train_steps) - 1, 0))


def extra_save_eval_steps(cfg) -> frozenset[int]:
    """Absolute global optimizer steps; never shifted by a resume start step."""
    values = cfg.get("extra_save_eval_steps", []) or []
    if isinstance(values, (str, bytes, Integral)):
        raise ValueError("extra_save_eval_steps must be a list of positive integers")
    if any(isinstance(v, bool) or not isinstance(v, Integral) or v <= 0 for v in values):
        raise ValueError("extra_save_eval_steps must be a list of positive integers")
    return frozenset(int(v) for v in values)


def extra_eval_steps(cfg) -> frozenset[int]:
    """Evaluation-only optimizer steps; do not create a checkpoint."""
    values = cfg.get("extra_eval_steps", []) or []
    if isinstance(values, (str, bytes, Integral)):
        raise ValueError("extra_eval_steps must be a list of positive integers")
    if any(isinstance(v, bool) or not isinstance(v, Integral) or v <= 0 for v in values):
        raise ValueError("extra_eval_steps must be a list of positive integers")
    return frozenset(int(v) for v in values)
