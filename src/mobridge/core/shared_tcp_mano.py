"""Shared TCP plus MANO PCA flow states and clean-output-only hand decoding.

MANO assets are loaded lazily by evaluation, never by the training forward or
ODE solver. Shape is a fixed target-hand condition, not a predicted variable.
"""
from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np
import torch

from .flow_matching import FlowMatchingPair
from .shared_tcp_hand import (
    TCP_DIMS, GRIP_DIMS, HUMAN_SOURCES, ROBOT_SOURCES, human_rows,
    clean_endpoint, decode_shared_tcp_hand_action,
)


PROTOCOL = "shared_tcp_mano_pca_fm_v1"
ACTION_DIM = 80
PROPRIO_DIM = 102
HAND_SLICE = slice(20, 80)
MANO_SLICE = HAND_SLICE
PCA_COMPONENTS = 30


@lru_cache(maxsize=8)
def _pca_inverse(basis_bytes):
    basis = np.frombuffer(basis_bytes, dtype=np.float64).reshape(30, 45)
    if np.linalg.matrix_rank(basis) != 30:
        raise ValueError("MANO PCA basis must have rank30")
    return np.linalg.pinv(basis)


def action_structure_mask(sources: Sequence[str], *, device=None):
    human = human_rows(sources, device=device)
    mask = torch.ones(len(sources), ACTION_DIM, dtype=torch.bool, device=device)
    mask[:, GRIP_DIMS] = ~human[:, None]
    mask[:, HAND_SLICE] = human[:, None]
    return mask


def sanitize_action(action: torch.Tensor, sources: Sequence[str]):
    if action.ndim < 2 or action.shape[0] != len(sources) or action.shape[-1] != ACTION_DIM:
        raise ValueError("Shared TCP/MANO actions must be [B,...,80] with one source per row")
    mask = action_structure_mask(sources, device=action.device)
    mask = mask.reshape((len(sources),) + (1,) * (action.ndim - 2) + (ACTION_DIM,))
    return action.masked_fill(~mask, 0)


def sanitize_action_pair(pair: FlowMatchingPair, sources: Sequence[str]):
    return FlowMatchingPair(noisy=sanitize_action(pair.noisy, sources),
        timestep=pair.timestep, target_velocity=sanitize_action(pair.target_velocity, sources),
        noise=sanitize_action(pair.noise, sources))


def pca_from_axis_angle(theta, mean, basis, *, tolerance=1e-5):
    """Recover fitted PCA coefficients, not PCA-project arbitrary 45D poses.

The cache stores absolute axis-angle including the MANO mean. MANO's supplied
30x45 basis is not assumed orthonormal: solve in FP64 with a pseudoinverse and
reject poses outside its span instead of silently changing the fit target.
"""
    theta, mean, basis = (np.asarray(x, dtype=np.float64) for x in (theta, mean, basis))
    if theta.shape[-1:] != (45,) or mean.shape != (45,) or basis.shape != (30, 45):
        raise ValueError("Expected theta[...,45], MANO mean[45], basis[30,45]")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("PCA reconstruction tolerance must be positive and finite")
    if not all(np.isfinite(x).all() for x in (theta, mean, basis)):
        raise ValueError("MANO PCA recovery requires finite valid fitted poses")
    coefficients = (theta - mean) @ _pca_inverse(basis.tobytes())
    # Check the precision actually returned to the dataset, not FP64 only.
    result = coefficients.astype(np.float32)
    error = np.max(np.abs(mean + result.astype(np.float64) @ basis - theta), initial=0.)
    if error > tolerance:
        raise ValueError(f"MANO PCA roundtrip error {error:.8g} exceeds {tolerance:.8g} rad")
    return result


class ManoCleanDecoder:
    """Persistent FP32 joint-only MANO pair, outside trainable model state."""

    def __init__(self, models, *, model_identity=None, left_shapedirs_corrected=False):
        if set(models) != {"left", "right"}:
            raise ValueError("MANO clean decoder needs both anatomical sides")
        self.models = {side: model.float().eval().requires_grad_(False)
                       for side, model in models.items()}
        self.model_identity = dict(model_identity or {})
        self.left_shapedirs_corrected = bool(left_shapedirs_corrected)

    def decode_local(self, coefficients, betas, state_valid):
        """Return points[B,T,2,21,3] and absolute pose[B,T,2,45].

        No global MANO orient/translation is predicted. The caller applies the
        shared TCP after removing MANO's local TCP gauge. Invalid target shape
        or missing first-frame state remains invalid, not a mean-hand fallback.
        """
        if coefficients.ndim != 4 or coefficients.shape[-2:] != (2, 30):
            raise ValueError("MANO coefficients must be [B,T,2,30]")
        b, t = coefficients.shape[:2]
        if betas.shape != (b, 2, 10) or state_valid.shape != (b, 2):
            raise ValueError("MANO target beta/state shapes must be [B,2,10]/[B,2]")
        points = coefficients.new_full((b, t, 2, 21, 3), float("nan"), dtype=torch.float32)
        poses = coefficients.new_full((b, t, 2, 45), float("nan"), dtype=torch.float32)
        valid = (state_valid.to(device=coefficients.device, dtype=torch.bool)[:, None]
                 & torch.isfinite(coefficients).all(-1)
                 & torch.isfinite(betas.to(coefficients.device)).all(-1)[:, None])
        for side_index, side in enumerate(("left", "right")):
            model = self.models[side]
            selected = valid[:, :, side_index]
            if not selected.any():
                continue
            device = model.mean.device
            with torch.autocast(device_type=device.type, enabled=False):
                c = coefficients[:, :, side_index][selected].to(device=device, dtype=torch.float32)
                beta = betas[:, None, side_index].expand(-1, t, -1)[selected.to(betas.device)]
                beta = beta.to(device=device, dtype=torch.float32)
                pose = model.mean + c @ model.basis
                joints = model(beta, pose, pose.new_zeros(len(pose), 3))
            poses[:, :, side_index][selected] = pose.to(poses.device)
            points[:, :, side_index][selected] = joints.to(points.device)
        return dict(points=points, hand_pose_axis_angle=poses, valid=valid)


@lru_cache(maxsize=4)
def _cached_decoder(paths_and_stats, smplx_package, device):
    # Stat is part of the key so replacing a model at the same path cannot
    # silently reuse stale weights. Hashes bind the actual licensed assets.
    from .mano import JointOnlyMano, load_mano_model
    models, identities = {}, {}
    for side, path, _size, _mtime_ns in paths_and_stats:
        with open(path, "rb") as handle:
            identities[side.upper()] = hashlib.file_digest(handle, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _sha256(handle)
        models[side] = load_mano_model(Path(path))
    corrected = np.abs(models["left"]["shapedirs"][:, 0] - models["right"]["shapedirs"][:, 0]).sum() < 1
    if corrected:
        models["left"]["shapedirs"] = np.asarray(models["left"]["shapedirs"]).copy()
        models["left"]["shapedirs"][:, 0] *= -1
    return ManoCleanDecoder({side: JointOnlyMano(value, device=device, smplx_package=smplx_package)
                             for side, value in models.items()},
                            model_identity=identities, left_shapedirs_corrected=corrected)


def _sha256(handle):
    digest = hashlib.sha256()
    for block in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def get_mano_decoder(mano_dir, smplx_package=None, device="cpu", expected_models=None):
    paths = []
    for side in ("left", "right"):
        path = (Path(mano_dir) / f"MANO_{side.upper()}.pkl").resolve(strict=True)
        stat = path.stat()
        paths.append((side, str(path), stat.st_size, stat.st_mtime_ns))
    decoder = _cached_decoder(tuple(paths), None if smplx_package is None else str(smplx_package), str(torch.device(device)))
    if expected_models is not None:
        expected = {str(key).upper(): value for key, value in expected_models.items()}
        if expected != decoder.model_identity:
            raise ValueError("MANO decoder licensed model identity does not match the fitted target cache")
    return decoder


def decode_shared_tcp_mano_action(action_raw, *, initial_tcp_position, initial_tcp_rotation,
                                  sources, mano_betas, mano_state_valid,
                                  initial_tcp_valid=None, decoder):
    """Decode clean denormalized FM output using the target's fixed MANO shape.

    Shared pose is p=p0+dp, R=dR@R0. The MANO local joints are re-gauged to
    their own virtual TCP before placement. This operation is never applied to
    noisy states/velocities, and numerical validity is not visibility.
    """
    if action_raw.ndim != 3 or action_raw.shape[-1] != ACTION_DIM:
        raise ValueError("Decoded TCP/MANO action must be [B,T,80]")
    b, t = action_raw.shape[:2]
    if len(sources) != b:
        raise ValueError("One source is required per decoded sample")
    raw = action_raw.float()
    human = human_rows(sources, device=raw.device)
    state_valid = mano_state_valid.to(device=raw.device, dtype=torch.bool)
    if state_valid.shape != (b, 2):
        raise ValueError("mano_state_valid must be [B,2]")
    if not human.any():
        decoded = dict(points=raw.new_full((b, t, 2, 21, 3), float("nan")),
                       hand_pose_axis_angle=raw.new_full((b, t, 2, 45), float("nan")))
    else:
        if decoder is None:
            raise ValueError("A MANO decoder is required for human clean-output evaluation")
        decoded = decoder.decode_local(raw[..., HAND_SLICE].reshape(b, t, 2, 30),
                                       mano_betas, state_valid & human[:, None])
    # Reuse the already tested TCP composition and virtual-gripper gauge; the
    # 146D temporary is a clean-output conversion, not an FM/train interface.
    local = decoded["points"].to(raw.device)
    legacy_clean = torch.cat((raw[..., :20], local.reshape(b, t, 126)), -1)
    result = decode_shared_tcp_hand_action(legacy_clean,
        initial_tcp_position=initial_tcp_position, initial_tcp_rotation=initial_tcp_rotation,
        initial_tcp_valid=initial_tcp_valid, sources=sources)
    result["hand_pose_axis_angle"] = decoded["hand_pose_axis_angle"].to(raw.device)
    result["mano_state_valid"] = state_valid & human[:, None]
    # Missing target shape/state is not a numerically degenerate predicted hand.
    result["hand_degenerate"] &= state_valid[:, None]
    return result
