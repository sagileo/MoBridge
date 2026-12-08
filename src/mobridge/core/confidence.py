"""Map per-element annotation confidence to action supervision weights."""
import math

import torch


def confidence_loss_weights(confidence, config=None):
    config = config or {}
    mode = config.get("confidence_weighting", "linear")
    tau = config.get("confidence_threshold", 0.1)
    gain = config.get("confidence_growth", 8.0)
    if mode not in ("linear", "saturating"):
        raise ValueError("confidence_weighting must be linear or saturating")
    if not math.isfinite(tau) or not 0 <= tau < 1 or not math.isfinite(gain) or gain <= 0:
        raise ValueError("Invalid confidence weighting threshold/growth")
    if mode == "linear":
        return confidence
    delta = (confidence - tau).clamp_min(0)
    rise = -torch.expm1(-gain * delta) / (-math.expm1(-gain * (1 - tau)))
    mapped = tau + (1 - tau) * rise
    return torch.where(confidence <= tau, confidence,
                       torch.where(confidence >= 1, torch.ones_like(confidence), mapped))
