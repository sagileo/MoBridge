"""Call-local contexts for opt-in captioned self / empty-reference training."""
from __future__ import annotations


def empty_reference_enabled(cfg):
    options = (cfg.disentangled_stage1 or {}).get("long_sequence") or {}
    if not options.get("enabled", False):
        return False
    if (options.get("protocol") != "chunk13_joint61_v1"
            or options.get("reference_text_policy") != "always_empty_v1"):
        raise ValueError("Long-sequence reference text requires chunk13_joint61_v1/always_empty_v1")
    return True


def context_payload(state):
    """Preserve separate R/G conditioning through every MoT entry point.

    The tensors live in the forward state, not a mutable layer cache: activation
    checkpoint replay must see exactly the same contexts as its original call.
    """
    payload = dict(context=state["context"], mask=state["context_mask"])
    if "context_segments" in state:
        payload["segments"] = state["context_segments"]
    return payload
