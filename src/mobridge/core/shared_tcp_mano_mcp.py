"""Opt-in mixed-MCP TCP frame; existing MANO fit/decoder contracts stay intact.

The metric centre/aperture still use thumbTip and .7 indexTip + .3 middleTip.
Only orientation changes, to a HumanEgo-inspired frame from thumb MCP (21-point
index 2, not CMC 1), the mixed index/middle MCP and wrist. This is not the
unmodified HumanEgo convention. Robot labels and MANO local pose/beta are not
changed by this module.
"""
from __future__ import annotations

import numpy as np
import torch

from .shared_tcp_hand import human_rows, rotation_6d_to_matrix

TCP_FRAME_PROTOCOL = "humanego_mixed_mcp_tcp_v1"
LEGACY_TCP_FRAME_PROTOCOL = "legacy_tip_tcp_v1"
ORIENTATION_JOINTS = (0, 2, 5, 9)
TIP_JOINTS = (4, 8, 12)


def validate_tcp_frame_protocol(value=None):
    protocol = LEGACY_TCP_FRAME_PROTOCOL if value is None else str(value)
    if protocol not in (LEGACY_TCP_FRAME_PROTOCOL, TCP_FRAME_PROTOCOL):
        raise ValueError(f"Unknown TCP frame protocol: {protocol}")
    return protocol


def mixed_mcp_frame(points, point_valid=None, confidence=None, *, eps=1e-6):
    """Return a vectorized NumPy frame for [...,left/right,21,xyz] points.

    x_H points from thumb MCP to mixed MCP, y_H from wrist towards their
    midpoint (orthogonalized against x_H), z_H=x_H cross y_H. The fixed proper
    axis conversion R=[y_H,-s*z_H,-s*x_H], s=(-1,+1), preserves the common
    approach-x/closure-z semantics. Columns of R are axes in input coordinates.
    A finite identity is only a placeholder for invalid orientation; callers
    must retain rotation_valid. Confidence missingness is resolved upstream.
    """
    p = np.asarray(points, np.float64)
    if p.shape[-3:] != (2, 21, 3):
        raise ValueError("Mixed-MCP points must end in [2,21,3]")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("Mixed-MCP epsilon must be finite and positive")
    shape = p.shape[:-1]
    admitted = np.isfinite(p).all(-1)
    if point_valid is not None:
        mask = np.asarray(point_valid, bool)
        if mask.shape != shape:
            raise ValueError("Mixed-MCP validity must match point slots")
        admitted &= mask
    conf = np.ones(shape, np.float64) if confidence is None else np.asarray(confidence, np.float64)
    if conf.shape != shape:
        raise ValueError("Mixed-MCP confidence must match point slots")
    admitted &= np.isfinite(conf) & (conf > 0) & (conf <= 1)
    conf = np.where(admitted, conf, 0.)
    safe = np.where(np.isfinite(p), p, 0.)

    virtual_tip = .7 * safe[..., 8, :] + .3 * safe[..., 12, :]
    center = .5 * (safe[..., 4, :] + virtual_tip)
    opening = np.linalg.norm(safe[..., 4, :] - virtual_tip, axis=-1)
    position_valid = admitted[..., TIP_JOINTS].all(-1)
    position_confidence = np.where(position_valid, conf[..., TIP_JOINTS].min(-1), 0.)

    m = .7 * safe[..., 5, :] + .3 * safe[..., 9, :]
    lateral = m - safe[..., 2, :]
    lateral_norm = np.linalg.norm(lateral, axis=-1)
    x_h = lateral / np.maximum(lateral_norm[..., None], eps)
    approach = .5 * (m + safe[..., 2, :]) - safe[..., 0, :]
    approach -= np.sum(approach * x_h, axis=-1, keepdims=True) * x_h
    approach_norm = np.linalg.norm(approach, axis=-1)
    y_h = approach / np.maximum(approach_norm[..., None], eps)
    z_h = np.cross(x_h, y_h)
    sign = np.array((-1., 1.)).reshape((1,) * (p.ndim - 3) + (2, 1))
    rotation = np.stack((y_h, -sign * z_h, -sign * x_h), axis=-1)
    valid = (admitted[..., ORIENTATION_JOINTS].all(-1)
             & (lateral_norm > eps) & (approach_norm > eps))
    rotation = np.where(valid[..., None, None], rotation, np.eye(3))
    return dict(rotation=rotation, rotation_valid=valid,
        rotation_confidence=np.where(valid, conf[..., ORIENTATION_JOINTS].min(-1), 0.),
        center=np.where(position_valid[..., None], center, 0.),
        position_valid=position_valid, position_confidence=position_confidence,
        opening_m=np.where(position_valid, opening, 0.), opening_valid=position_valid.copy(),
        opening_confidence=position_confidence.copy())


def canonicalize_hand_keypoints_mcp(points: torch.Tensor, eps: float = 1e-6):
    """Remove the mixed-MCP gauge from clean predicted MANO joints only.

    A closed aperture does not make the MCP frame degenerate. All decoded
    joints must nevertheless be finite; numerical validity is not visibility.
    No smoothing, framewise adaptive weights or fallback orientation is used.
    """
    if points.shape[-3:] != (2, 21, 3):
        raise ValueError("Local hand keypoints must end in [2,21,3]")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("Mixed-MCP epsilon must be finite and positive")
    with torch.autocast(device_type=points.device.type, enabled=False):
        points = points.float()
        finite = torch.isfinite(points).all(dim=(-1, -2))
        safe = torch.nan_to_num(points)
        virtual_tip = .7 * safe[..., 8, :] + .3 * safe[..., 12, :]
        center = .5 * (safe[..., 4, :] + virtual_tip)
        width = torch.linalg.vector_norm(safe[..., 4, :] - virtual_tip, dim=-1)
        m = .7 * safe[..., 5, :] + .3 * safe[..., 9, :]
        lateral = m - safe[..., 2, :]
        lateral_norm = torch.linalg.vector_norm(lateral, dim=-1)
        x_h = lateral / lateral_norm[..., None].clamp_min(eps)
        approach = .5 * (m + safe[..., 2, :]) - safe[..., 0, :]
        approach = approach - (approach * x_h).sum(-1, keepdim=True) * x_h
        approach_norm = torch.linalg.vector_norm(approach, dim=-1)
        y_h = approach / approach_norm[..., None].clamp_min(eps)
        z_h = torch.linalg.cross(x_h, y_h)
        sign = points.new_tensor((-1., 1.)).reshape((1,) * (points.ndim - 3) + (2, 1))
        valid = finite & (lateral_norm > eps) & (approach_norm > eps)
        rotation = torch.stack((y_h, -sign * z_h, -sign * x_h), -1)
        rotation = torch.where(valid[..., None, None], rotation, torch.eye(3, device=points.device))
        canonical = torch.matmul(safe - center[..., None, :], rotation)
        return dict(keypoints=canonical.masked_fill(~valid[..., None, None], float("nan")),
            opening_m=width.masked_fill(~valid, float("nan")), valid=valid,
            gauge_center=center, gauge_rotation=rotation)


def decode_shared_tcp_mano_action(action_raw, *, initial_tcp_position, initial_tcp_rotation,
                                  sources, mano_betas, mano_state_valid,
                                  initial_tcp_valid=None, decoder,
                                  tcp_frame_protocol=LEGACY_TCP_FRAME_PROTOCOL):
    """Decode one explicitly versioned TCP frame, without refitting MANO.

    The legacy branch delegates exactly to the unchanged original decoder.
    In the new branch MANO is evaluated once, re-gauged with the same MCP
    convention as labels, then placed at p0+dp and dR@R0. No noisy FM state,
    velocity, local pose coefficient or target shape is altered.
    """
    protocol = validate_tcp_frame_protocol(tcp_frame_protocol)
    if protocol == LEGACY_TCP_FRAME_PROTOCOL:
        from .shared_tcp_mano import decode_shared_tcp_mano_action as legacy
        return legacy(action_raw, initial_tcp_position=initial_tcp_position,
            initial_tcp_rotation=initial_tcp_rotation, sources=sources, mano_betas=mano_betas,
            mano_state_valid=mano_state_valid, initial_tcp_valid=initial_tcp_valid, decoder=decoder)
    if action_raw.ndim != 3 or action_raw.shape[-1] != 80:
        raise ValueError("Decoded TCP/MANO action must be [B,T,80]")
    b, t = action_raw.shape[:2]
    if len(sources) != b:
        raise ValueError("One source is required per decoded sample")
    if initial_tcp_position.shape != (b, 2, 3) or initial_tcp_rotation.shape != (b, 2, 3, 3):
        raise ValueError("Initial TCP shapes must be [B,2,3] and [B,2,3,3]")
    raw = action_raw.float()
    human = human_rows(sources, device=raw.device)
    state_valid = mano_state_valid.to(device=raw.device, dtype=torch.bool)
    if state_valid.shape != (b, 2) or mano_betas.shape != (b, 2, 10):
        raise ValueError("MANO target beta/state shapes must be [B,2,10]/[B,2]")
    if not human.any():
        decoded = dict(points=raw.new_full((b, t, 2, 21, 3), float("nan")),
                       hand_pose_axis_angle=raw.new_full((b, t, 2, 45), float("nan")))
    else:
        if decoder is None:
            raise ValueError("A MANO decoder is required for human clean-output evaluation")
        decoded = decoder.decode_local(raw[..., 20:].reshape(b, t, 2, 30),
                                       mano_betas, state_valid & human[:, None])
    gauge = canonicalize_hand_keypoints_mcp(decoded["points"].to(raw.device))
    p0, r0 = initial_tcp_position.to(raw), initial_tcp_rotation.to(raw)
    dp = torch.stack((raw[..., :3], raw[..., 10:13]), -2)
    dr, rotation_valid = rotation_6d_to_matrix(torch.stack((raw[..., 3:9], raw[..., 13:19]), -2))
    position, rotation = p0[:, None] + dp, dr @ r0[:, None]
    safe_r0 = torch.nan_to_num(r0)
    orthogonal = (safe_r0.transpose(-1, -2) @ safe_r0 - torch.eye(3, device=raw.device)).abs().amax((-1, -2))
    initial_valid = (torch.isfinite(p0).all(-1) & torch.isfinite(r0).all((-1, -2))
                     & (orthogonal < 1e-3) & (torch.linalg.det(safe_r0) > 0))
    if initial_tcp_valid is not None:
        if initial_tcp_valid.shape != (b, 2):
            raise ValueError("initial_tcp_valid must be [B,2]")
        initial_valid &= initial_tcp_valid.to(device=raw.device, dtype=torch.bool)
    tcp_valid = rotation_valid & initial_valid[:, None] & torch.isfinite(position).all(-1)
    hand_valid = gauge["valid"] & tcp_valid & human[:, None, None] & state_valid[:, None]
    point_valid = hand_valid[..., None].expand(-1, -1, -1, 21)
    local = gauge["keypoints"].masked_fill(~point_valid[..., None], float("nan"))
    global_points = local @ rotation.transpose(-1, -2) + position[..., None, :]
    robot_opening = torch.stack((raw[..., 9], raw[..., 19]), -1)
    opening = torch.where(human[:, None, None], gauge["opening_m"], robot_opening)
    opening_valid = (torch.where(human[:, None, None], hand_valid, tcp_valid)
                     & torch.isfinite(opening) & (opening >= 0))
    return dict(hand_points_local=local, hand_points_c0=global_points,
        opening_m=opening.masked_fill(~opening_valid, float("nan")), opening_valid=opening_valid,
        hand_decode_valid=hand_valid, hand_keypoint_valid=point_valid,
        hand_degenerate=~gauge["valid"] & human[:, None, None] & state_valid[:, None],
        tcp_rotation_valid=rotation_valid, tcp_valid=tcp_valid,
        tcp_position=position, tcp_rotation=rotation,
        hand_gauge_center=gauge["gauge_center"], hand_gauge_rotation=gauge["gauge_rotation"],
        hand_pose_axis_angle=decoded["hand_pose_axis_angle"].to(raw.device),
        mano_state_valid=state_valid & human[:, None])
