"""Embodiment and action-space interface routing for five-source training."""
from __future__ import annotations

SHARED_HUMAN_ROUTES = {
    "agibot": "agibot",
    "egodex": "human",
    "egovid": "human",
    "realsource": "realsource",
    "galaxea_r1lite": "galaxea_r1lite",
}
SHARED_HUMAN_EMBODIMENT_IDS = {
    "egodex": 0,
    "egovid": 0,
    "agibot": 1,
    "realsource": 2,
    "galaxea_r1lite": 3,
}


def source_interface_routes(cfg):
    """Map dataset source names to learned action/proprio interface spaces."""
    spaces = tuple(cfg.action_space_ids or ())
    groups = cfg.disentangled_stage1 or {}
    mapping = groups.get("source_action_space_ids")
    policy = (groups.get("cross_pair") or {}).get("human_interface_protocol")
    if mapping is None:
        if policy == "shared_human_v1":
            raise ValueError("shared_human_v1 requires explicit source_action_space_ids")
        return {name: name for name in spaces}
    mapping = dict(mapping)
    if (policy != "shared_human_v1" or mapping != SHARED_HUMAN_ROUTES
            or set(spaces) != set(mapping.values()) or len(spaces) != 4):
        raise ValueError("Shared human interfaces require the five-source shared_human_v1 routes")
    return mapping
