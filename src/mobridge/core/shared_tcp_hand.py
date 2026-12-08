"""Torch-only numerics for the shared TCP and local-hand FM interface.

The first twenty slots retain the existing two-arm 9D pose + gripper layout.
Human gripper slots are structural padding: their opening is derived from the
decoded local hand. Robot hand slots are structural padding. Structural padding
is distinct from missing or low-confidence annotations.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch

from .flow_matching import FlowMatchingPair


PROTOCOL = "shared_tcp_hand_keypoint_fm_v1"
ACTION_DIM = 146
PROPRIO_DIM = 188
TCP_DIMS = tuple(range(9)) + tuple(range(10, 19))
GRIP_DIMS = (9, 19)
HAND_SLICE = slice(20, 146)
HUMAN_SOURCES = frozenset(("egodex", "egovid", "human"))
ROBOT_SOURCES = frozenset(("agibot", "realsource", "galaxea_r1lite", "robotwin"))


def human_rows(sources: Sequence[str], *, device=None) -> torch.Tensor:
    unknown = set(sources) - HUMAN_SOURCES - ROBOT_SOURCES
    if unknown:
        raise ValueError(f"Unknown shared TCP source(s): {sorted(unknown)}")
    return torch.tensor([source in HUMAN_SOURCES for source in sources],
                        dtype=torch.bool, device=device)


def action_structure_mask(sources: Sequence[str], *, device=None) -> torch.Tensor:
    """Return [B,146] existence, not annotation validity or confidence."""
    human = human_rows(sources, device=device)
    mask = torch.ones(len(sources), ACTION_DIM, dtype=torch.bool, device=device)
    mask[:, GRIP_DIMS] = ~human[:, None]
    mask[:, HAND_SLICE] = human[:, None]
    return mask


def sanitize_action(action: torch.Tensor, sources: Sequence[str]) -> torch.Tensor:
    if action.ndim < 2 or action.shape[0] != len(sources) or action.shape[-1] != ACTION_DIM:
        raise ValueError("Shared TCP actions must be [B,...,146] with one source per row")
    mask = action_structure_mask(sources, device=action.device)
    mask = mask.reshape((len(sources),) + (1,) * (action.ndim - 2) + (ACTION_DIM,))
    return action.masked_fill(~mask, 0)


def sanitize_action_pair(pair: FlowMatchingPair, sources: Sequence[str]) -> FlowMatchingPair:
    return FlowMatchingPair(
        noisy=sanitize_action(pair.noisy, sources), timestep=pair.timestep,
        target_velocity=sanitize_action(pair.target_velocity, sources),
        noise=sanitize_action(pair.noise, sources))


def clean_endpoint(noisy: torch.Tensor, velocity: torch.Tensor,
                   timestep: torch.Tensor, *, num_train_timesteps: int = 1000) -> torch.Tensor:
    """Wan convention: x_sigma=(1-sigma)*x0+sigma*eps, v=eps-x0."""
    if noisy.shape != velocity.shape or timestep.shape != (noisy.shape[0],):
        raise ValueError("Clean endpoint requires matching samples and a [B] timestep")
    if num_train_timesteps <= 0:
        raise ValueError("num_train_timesteps must be positive")
    sigma = timestep.float().reshape((-1,) + (1,) * (noisy.ndim - 1)) / num_train_timesteps
    return noisy.float() - sigma * velocity.float()


def rotation_6d_to_matrix(value: torch.Tensor, eps: float = 1e-8):
    """First-two-columns concatenation, matching disentangled_geometry.py.

    Degenerate rotations are reported, not silently accepted as GT rotations.
    The returned finite matrix is for safe arithmetic; callers must use valid.
    """
    if value.shape[-1] != 6:
        raise ValueError("Rotation representation must end in six coordinates")
    value = value.float()
    finite = torch.isfinite(value).all(-1)
    safe = torch.nan_to_num(value)
    first, second = safe[..., :3], safe[..., 3:]
    first_norm = torch.linalg.vector_norm(first, dim=-1, keepdim=True)
    x = first / first_norm.clamp_min(eps)
    orthogonal = second - (x * second).sum(-1, keepdim=True) * x
    second_norm = torch.linalg.vector_norm(orthogonal, dim=-1, keepdim=True)
    y = orthogonal / second_norm.clamp_min(eps)
    z = torch.linalg.cross(x, y)
    valid = finite & (first_norm[..., 0] > eps) & (second_norm[..., 0] > eps)
    return torch.stack((x, y, z), -1), valid


def canonicalize_hand_keypoints(points: torch.Tensor, eps: float = 1e-6):
    """Canonicalize predicted local joints to their own virtual TCP gauge.

    Layout is [...,left/right,21,xyz], with wrist0/thumbTip4/indexTip8/
    middleTip12. x is approach, z is closure. No MANO/FK, GT fitting or shape
    substitution is performed. Invalid predicted geometry remains explicitly
    invalid (NaNs in decoded points), with a diagnostic boolean.
    """
    if points.shape[-3:] != (2, 21, 3):
        raise ValueError("Local hand keypoints must end in [2,21,3]")
    points = points.float()
    finite = torch.isfinite(points).all(dim=(-1, -2))
    safe = torch.nan_to_num(points)
    thumb = safe[..., 4, :]
    virtual_finger = .7 * safe[..., 8, :] + .3 * safe[..., 12, :]
    center = .5 * (thumb + virtual_finger)
    separation = thumb - virtual_finger
    width = torch.linalg.vector_norm(separation, dim=-1)
    sign = points.new_tensor((-1., 1.)).reshape((1,) * (points.ndim - 3) + (2, 1))
    z = sign * separation / width[..., None].clamp_min(eps)
    approach = virtual_finger - safe[..., 0, :]
    cross = torch.linalg.cross(z, approach)
    cross_norm = torch.linalg.vector_norm(cross, dim=-1)
    y = cross / cross_norm[..., None].clamp_min(eps)
    x = torch.linalg.cross(y, z)
    rotation = torch.stack((x, y, z), -1)
    valid = finite & (width > eps) & (cross_norm > eps)
    # Row-vector form of R^T (P-center).
    canonical = torch.matmul(safe - center[..., None, :], rotation)
    canonical = canonical.masked_fill(~valid[..., None, None], float("nan"))
    return dict(keypoints=canonical, opening_m=width.masked_fill(~valid, float("nan")),
                valid=valid, gauge_center=center, gauge_rotation=rotation)


def decode_shared_tcp_hand_action(action_raw: torch.Tensor, *,
                                  initial_tcp_position: torch.Tensor,
                                  initial_tcp_rotation: torch.Tensor,
                                  sources: Sequence[str],
                                  initial_tcp_valid: torch.Tensor | None = None):
    """Decode already denormalized actions to metric local/global joints.

    Inputs: action [B,T,146], p0 [B,2,3], R0 [B,2,3,3]. The 126 hand
    coordinates are absolute in the moving TCP frame, not increments from q0.
    TCP targets use fixed-initial-camera deltas: p=p0+dp, R=dR@R0.
    Canonicalization does not alter the independently predicted TCP trajectory;
    it removes inconsistent local translation/rotation gauge before combining
    the representations. Robot hand outputs are N/A, not fabricated zeros.
    hand_decode_valid reports numerical decodability, not visibility/presence
    or ground-truth annotation confidence.
    """
    if action_raw.ndim != 3 or action_raw.shape[-1] != ACTION_DIM:
        raise ValueError("Decoded action must be [B,T,146]")
    batch = action_raw.shape[0]
    expected = ((initial_tcp_position, (batch, 2, 3)),
                (initial_tcp_rotation, (batch, 2, 3, 3)))
    if any(tuple(value.shape) != shape for value, shape in expected):
        raise ValueError("Initial TCP/hand shapes do not match [B,2,...]")
    raw = action_raw.float()
    p0 = initial_tcp_position.to(raw)
    r0 = initial_tcp_rotation.to(raw)
    if len(sources) != batch:
        raise ValueError("One source is required per decoded sample")
    human = human_rows(sources, device=raw.device)[:, None, None]
    delta_position = torch.stack((raw[..., :3], raw[..., 10:13]), -2)
    delta_rotation, rotation_valid = rotation_6d_to_matrix(
        torch.stack((raw[..., 3:9], raw[..., 13:19]), -2))
    position = p0[:, None] + delta_position
    rotation = delta_rotation @ r0[:, None]
    local_unconstrained = raw[..., HAND_SLICE].reshape(batch, -1, 2, 21, 3)
    result = canonicalize_hand_keypoints(local_unconstrained)
    safe_r0 = torch.nan_to_num(r0)
    orthogonal = (safe_r0.transpose(-1, -2) @ safe_r0 - torch.eye(3, device=raw.device)).abs().amax(dim=(-1, -2))
    initial_finite = (torch.isfinite(p0).all(-1) & torch.isfinite(r0).all(dim=(-1, -2))
                      & (orthogonal < 1e-3) & (torch.linalg.det(safe_r0) > 0))
    if initial_tcp_valid is not None:
        if initial_tcp_valid.shape != (batch, 2):
            raise ValueError("initial_tcp_valid must be [B,2]")
        initial_finite &= initial_tcp_valid.to(device=raw.device, dtype=torch.bool)
    tcp_valid = rotation_valid & initial_finite[:, None] & torch.isfinite(position).all(-1)
    hand_valid = result["valid"] & tcp_valid & human
    point_valid = hand_valid[..., None].expand(-1, -1, -1, 21)
    local = result["keypoints"].masked_fill(~point_valid[..., None], float("nan"))
    global_points = torch.matmul(local, rotation.transpose(-1, -2)) + position[..., None, :]
    robot_opening = torch.stack((raw[..., 9], raw[..., 19]), -1)
    opening = torch.where(human, result["opening_m"], robot_opening)
    opening_valid = torch.where(human, hand_valid, tcp_valid) & torch.isfinite(opening) & (opening >= 0)
    return dict(hand_points_local=local, hand_points_c0=global_points,
                opening_m=opening.masked_fill(~opening_valid, float("nan")), opening_valid=opening_valid,
                hand_decode_valid=hand_valid, hand_keypoint_valid=point_valid,
                hand_degenerate=~result["valid"] & human, tcp_rotation_valid=rotation_valid,
                tcp_valid=tcp_valid,
                tcp_position=position, tcp_rotation=rotation,
                hand_gauge_center=result["gauge_center"],
                hand_gauge_rotation=result["gauge_rotation"])
