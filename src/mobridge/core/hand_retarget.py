"""MANO finger and TCP-frame transforms used by cross-pair training."""
import numpy as np
from scipy.spatial.transform import Rotation

from .shared_tcp_mano_mcp import mixed_mcp_frame


def _finite(value, name):
    value = np.asarray(value, dtype=np.float64)
    if not np.isfinite(value).all():
        raise ValueError(f"{name} must be finite")
    return value


def compose_relative_pose(source_pose, target_pose0):
    """Transfer each joint's parent-local rotation relative to frame zero."""
    source = _finite(source_pose, "source_pose")
    target = _finite(target_pose0, "target_pose0")
    if source.ndim != 2 or source.shape[1] != 45 or not len(source) or target.shape != (45,):
        raise ValueError("Expected source_pose [T>=1,45] and target_pose0 [45]")
    src = Rotation.from_rotvec(source.reshape(-1, 3)).as_matrix().reshape(-1, 15, 3, 3)
    dst = Rotation.from_rotvec(target.reshape(15, 3)).as_matrix()
    relative = src[:1].swapaxes(-1, -2) @ src
    relative[0] = np.eye(3)
    result = Rotation.from_matrix((dst @ relative).reshape(-1, 3, 3)).as_rotvec().reshape(-1, 45)
    result[0] = target  # Keep the supplied axis-angle representative exactly.
    return result


def mixed_mcp_gauge(points, side):
    """Apply the shared two-hand TCP convention to a single hand without mirroring."""
    if side not in ("left", "right"):
        raise ValueError("side must be left or right")
    points = _finite(points, "points")
    if points.shape[-2:] != (21, 3):
        raise ValueError("points must end in [21,3]")
    gauge = mixed_mcp_frame(np.stack((points, points), axis=-3))
    index = ("left", "right").index(side)
    return dict(position=gauge["center"][..., index, :],
                rotation=gauge["rotation"][..., index, :, :],
                opening=gauge["opening_m"][..., index],
                valid=gauge["rotation_valid"][..., index] & gauge["position_valid"][..., index])
