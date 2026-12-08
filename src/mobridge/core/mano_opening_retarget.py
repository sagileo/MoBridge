"""Experimental fixed-shape MANO retargeting from a scalar aperture curve.

This is an underdetermined inverse-kinematics diagnostic, not a claim that an
aperture determines a unique or collision-free human grasp. It does not alter
the training model, fitted-pose cache, or clean-output decoder.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time

import torch


@dataclass(frozen=True)
class OpeningRetargetSettings:
    steps: int = 240
    learning_rate: float = .04
    opening_scale_m: float = .005
    pose_scale_rad: float = .35
    pose_weight: float = .003
    preserved_fingers_weight: float = .08
    velocity_scale_rad: float = .10
    velocity_weight: float = .003
    acceleration_scale_rad: float = .05
    acceleration_weight: float = .003
    tip_path_scale_m: float = .015
    tip_path_weight: float = .015
    max_joint_delta_rad: float = .85
    initial_width_tolerance_m: float = 1e-5
    width_success_tolerance_m: float = .002
    # The source TCP already supplies global rotation. A scalar norm alone
    # admits an opposing thumb/finger vector, which flips the reconstructed
    # hand when its per-frame TCP gauge is removed. False reproduces v1.
    directed_opening: bool = True
    direction_success_tolerance_degrees: float = 30.
    # Keep the historical weighted virtual finger by default. HumanEgo uses
    # the index fingertip alone; this changes only this offline solver.
    index_tip_weight: float = .7

    def __post_init__(self):
        if not isinstance(self.directed_opening, bool):
            raise ValueError("directed_opening must be a bool")
        if self.steps < 1 or int(self.steps) != self.steps:
            raise ValueError("steps must be a positive integer")
        for key, value in asdict(self).items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid retarget setting: {key}")
        for name in ("learning_rate", "opening_scale_m", "pose_scale_rad", "velocity_scale_rad",
                     "acceleration_scale_rad", "tip_path_scale_m", "max_joint_delta_rad",
                     "width_success_tolerance_m"):
            if getattr(self, name) <= 0:
                raise ValueError(f"Retarget setting must be positive: {name}")
        if not 0 < self.direction_success_tolerance_degrees < 90:
            raise ValueError("direction_success_tolerance_degrees must lie in (0,90)")
        if self.index_tip_weight > 1:
            raise ValueError("index_tip_weight must lie in [0,1]")


def virtual_opening(joints, *, index_tip_weight=.7):
    """Metric opening for Standard21 thumb4/index8/middle12.

    Weight .7 is the historical definition, while 1.0 is HumanEgo's
    thumb--index aperture. The endpoint branches avoid reading an unused
    fingertip (including any invalid values in it).
    """
    if not math.isfinite(index_tip_weight) or not 0 <= index_tip_weight <= 1:
        raise ValueError("index_tip_weight must lie in [0,1]")
    if index_tip_weight == 1:
        virtual = joints[..., 8, :]
    elif index_tip_weight == 0:
        virtual = joints[..., 12, :]
    else:
        # Preserve the exact legacy arithmetic, including float64 callers.
        middle_weight = .3 if index_tip_weight == .7 else 1-index_tip_weight
        virtual = index_tip_weight * joints[..., 8, :] + middle_weight * joints[..., 12, :]
    thumb = joints[..., 4, :]
    return torch.linalg.vector_norm(thumb - virtual, dim=-1), thumb, virtual


def _decode(model, coefficients, beta):
    b, t, _ = coefficients.shape
    pose = model.mean + coefficients @ model.basis
    joints = model(beta[:, None].expand(-1, t, -1).reshape(-1, 10),
                   pose.reshape(-1, 45), pose.new_zeros(b * t, 3)).reshape(b, t, 21, 3)
    return pose, joints


def _bounded_delta(unconstrained, basis, radius):
    """Stay in the PCA span and bound each joint's axis-angle displacement.

    This is a trust region around the supplied initial pose, NOT anatomical
    joint limits. The bound is applied during optimization, not after fitting.
    """
    pose_delta = (unconstrained @ basis).unflatten(-1, (15, 3))
    largest = torch.linalg.vector_norm(pose_delta, dim=-1).amax(-1, keepdim=True)
    scale = torch.clamp(radius / largest.clamp_min(1e-12), max=1.)
    return unconstrained * scale


def _time_deltas(time_seconds, batch, frames, *, device, dtype):
    """Validate a source clock once; preserve subsecond deltas before FP32 cast."""
    if time_seconds is None:
        return None
    clock = torch.as_tensor(time_seconds, device=device, dtype=torch.float64).detach()
    if clock.ndim == 1 and clock.shape == (frames,):
        clock = clock[None].expand(batch, -1)
    if clock.shape != (batch, frames):
        raise ValueError("time_seconds must be [T] or [B,T] matching target_width")
    dt = torch.diff(clock, dim=1)
    if not bool(torch.isfinite(clock).all()) or not bool((dt > 0).all()):
        raise ValueError("time_seconds must be finite and strictly increasing for every sequence")
    dt = dt.to(dtype=dtype)[..., None]
    if not bool(torch.isfinite(dt).all()) or not bool((dt > 0).all()):
        raise ValueError("time_seconds intervals cannot be represented in the pose dtype")
    return dt


def _temporal_pose_differences(pose, dt=None, reference_dt_s=2/9):
    """Reference-step-equivalent derivatives; None preserves legacy arithmetic."""
    if dt is None:
        return (pose[:, 1:]-pose[:, :-1],
                pose[:, 2:]-2*pose[:, 1:-1]+pose[:, :-2])
    physical_velocity = (pose[:, 1:]-pose[:, :-1])/dt
    physical_acceleration = (physical_velocity[:, 1:]-physical_velocity[:, :-1]) \
        / ((dt[:, 1:]+dt[:, :-1])*.5)
    return physical_velocity*reference_dt_s, physical_acceleration*reference_dt_s**2


def solve_opening_sequence(model, c0, beta, target_width, *, settings=None,
                           time_seconds=None, reference_dt_s=2/9):
    """Solve one hand or a same-anatomical-side batch on CPU.

    Args:
      model: frozen JointOnlyMano-compatible decoder with mean45/basis30x45.
      c0: initial PCA30, shape [30] or [B,30].
      beta: fixed identity10, shape [10] or [B,10].
      target_width: metric aperture [T] or [B,T], beginning at c0's aperture.
      time_seconds: optional strictly increasing physical clock [T] or [B,T].
        When provided, temporal priors use physical derivatives rescaled to a
        reference step. None retains the original per-step priors exactly.
      reference_dt_s: 2/9 second by default, the mean step of the historical
        thirteen samples across an eighty-frame interval at thirty FPS.

    Returns detached tensors with matching unbatched/batched leading dimensions
    and diagnostics per sequence. Optimization uses no future reference pose.
    The default remains per sampled step; callers opting into a source clock
    must preserve that clock rather than substituting target-camera FPS.
    """
    settings = settings or OpeningRetargetSettings()
    device = model.mean.device
    if device.type != "cpu":
        raise ValueError("This sanity solver is CPU-only; GPU execution requires a separate explicit workflow")
    c0 = torch.as_tensor(c0, device=device, dtype=torch.float32).detach().clone()
    beta = torch.as_tensor(beta, device=device, dtype=torch.float32).detach().clone()
    targets = torch.as_tensor(target_width, device=device, dtype=torch.float32).detach().clone()
    unbatched = c0.ndim == 1
    if unbatched:
        c0, beta, targets = c0[None], beta[None], targets[None]
    if (c0.ndim != 2 or c0.shape[1] != 30 or beta.shape != (len(c0), 10)
            or targets.ndim != 2 or len(targets) != len(c0) or targets.shape[1] < 2):
        raise ValueError("Require c0[B,30], beta[B,10], width[B,T>=2], or their unbatched forms")
    if not math.isfinite(reference_dt_s) or reference_dt_s <= 0:
        raise ValueError("reference_dt_s must be finite and positive")
    dt = _time_deltas(time_seconds, len(c0), targets.shape[1], device=device, dtype=c0.dtype)
    if model.mean.shape != (45,) or model.basis.shape != (30, 45):
        raise ValueError("Opening retargeting requires the existing MANO PCA30 decoder")
    if not all(bool(torch.isfinite(x).all()) for x in (c0, beta, targets)) or bool((targets < 0).any()):
        raise ValueError("Initial pose/shape and nonnegative target apertures must be finite")
    with torch.no_grad():
        initial_pose, initial_joints = _decode(model, c0[:, None], beta)
        initial_width, thumb0, virtual0 = virtual_opening(
            initial_joints, index_tip_weight=settings.index_tip_weight)
    if bool((initial_width[:, 0] - targets[:, 0]).abs().gt(settings.initial_width_tolerance_m).any()):
        raise ValueError("Target aperture at t=0 differs from the exact supplied initial MANO pose")
    if bool(initial_width.le(1e-6).any()):
        raise ValueError("Degenerate initial virtual gripper: no reliable closing direction")
    b, t = targets.shape
    baseline = c0[:, None].expand(-1, t, -1).clone()
    direction0 = (thumb0 - virtual0) / initial_width[..., None]
    desired_separation = targets[..., None] * direction0
    change = (targets - initial_width)[..., None]
    desired_thumb = thumb0 + .5 * change * direction0
    desired_virtual = virtual0 - .5 * change * direction0
    no_motion = bool((targets - initial_width).abs().le(1e-8).all())
    started = time.perf_counter()
    iterations = 0
    best_value = float("inf")
    best_coefficients = baseline
    last_terms = {}
    if not no_motion:
        # Anchor t=0 by construction, not a finite-weight loss. No gradient is
        # retained on the original initial parameters or frozen decoder.
        delta = torch.zeros(b, t-1, 30, device=device, requires_grad=True)
        optimizer = torch.optim.Adam([delta], lr=settings.learning_rate)
        for step in range(settings.steps):
            bounded = _bounded_delta(delta, model.basis, settings.max_joint_delta_rad)
            coefficients = torch.cat((c0[:, None], c0[:, None] + bounded), dim=1)
            pose, joints = _decode(model, coefficients, beta)
            width, thumb, virtual = virtual_opening(
                joints, index_tip_weight=settings.index_tip_weight)
            difference = pose - initial_pose
            temporal_velocity, temporal_acceleration = _temporal_pose_differences(pose, dt, reference_dt_s)
            terms = {
                "opening": ((width - targets) / settings.opening_scale_m).square().mean(),
                "directed_opening": (((thumb-virtual)-desired_separation)
                    / settings.opening_scale_m).square().sum(-1).mean(),
                "initial_pose": (difference / settings.pose_scale_rad).square().mean(),
                # MANO raw articulated order is index, middle, little, ring,
                # thumb (3 joints each); do not confuse it with Standard21.
                "preserved_fingers": (difference[..., 18:36] / settings.pose_scale_rad).square().mean(),
                "velocity": (temporal_velocity / settings.velocity_scale_rad).square().mean(),
                "acceleration": (temporal_acceleration
                    / settings.acceleration_scale_rad).square().mean() if t > 2 else pose.sum()*0,
                "tip_path": (((thumb - desired_thumb) / settings.tip_path_scale_m).square().mean()
                    + ((virtual - desired_virtual) / settings.tip_path_scale_m).square().mean()) / 2,
            }
            opening_loss = terms["directed_opening"] if settings.directed_opening else terms["opening"]
            loss = (opening_loss + settings.pose_weight * terms["initial_pose"]
                + settings.preserved_fingers_weight * terms["preserved_fingers"]
                + settings.velocity_weight * terms["velocity"]
                + settings.acceleration_weight * terms["acceleration"]
                + settings.tip_path_weight * terms["tip_path"])
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Nonfinite MANO aperture optimization objective")
            objective = float(loss.detach())
            if objective < best_value:
                best_value = objective
                best_coefficients = coefficients.detach().clone()
                last_terms = {key: float(value.detach()) for key, value in terms.items()}
            optimizer.zero_grad(set_to_none=True)
            delta.grad = torch.autograd.grad(loss, delta)[0]
            optimizer.step()
            iterations = step + 1
    elapsed = time.perf_counter() - started
    with torch.no_grad():
        pose, joints = _decode(model, best_coefficients, beta)
        width, thumb, virtual = virtual_opening(
            joints, index_tip_weight=settings.index_tip_weight)
        direction = (thumb-virtual)/width.clamp_min(1e-12)[..., None]
        direction_dot_initial = (direction*direction0).sum(-1).clamp(-1, 1)
        direction_angle = torch.rad2deg(torch.acos(direction_dot_initial))
        direction_dot_previous = (direction[:, 1:]*direction[:, :-1]).sum(-1).clamp(-1, 1)
        direction_step = torch.rad2deg(torch.acos(direction_dot_previous))
        error = (width - targets).abs()
        baseline_error = (initial_width - targets).abs()
        pose_change = (pose - initial_pose).unflatten(-1, (15, 3))
        joint_delta = torch.linalg.vector_norm(pose_change, dim=-1)
        per_sequence = []
        for i in range(b):
            positive_hemisphere = bool((direction_dot_initial[i] > 0).all())
            direction_pass = bool((width[i] > 1e-6).all()) and positive_hemisphere and bool(
                (direction_angle[i] <= settings.direction_success_tolerance_degrees).all())
            width_pass = bool((error[i] <= settings.width_success_tolerance_m).all())
            per_sequence.append(dict(
                width_mae_mm=float(error[i].mean()*1000),
                width_p95_mm=float(torch.quantile(error[i], .95)*1000),
                width_max_mm=float(error[i].max()*1000),
                copy_initial_width_mae_mm=float(baseline_error[i].mean()*1000),
                copy_initial_width_max_mm=float(baseline_error[i].max()*1000),
                opening_target_min_mm=float(targets[i].min()*1000),
                opening_target_max_mm=float(targets[i].max()*1000),
                max_joint_axis_angle_delta_rad=float(joint_delta[i].max()),
                ring_little_axis_angle_delta_rms_rad=float(pose_change[i, :, 6:12].square().mean().sqrt()),
                first_pose_exact=bool(torch.equal(best_coefficients[i, 0], c0[i])),
                width_tolerance_pass=width_pass,
                direction_max_degrees=float(direction_angle[i].max()),
                direction_max_step_degrees=float(direction_step[i].max()),
                direction_min_dot_initial=float(direction_dot_initial[i].min()),
                direction_positive_hemisphere=positive_hemisphere,
                direction_tolerance_pass=direction_pass,
                retarget_tolerance_pass=width_pass and direction_pass,
                anatomical_limits_checked=False, self_collision_checked=False,
            ))
    def output(value):
        value = value.detach()
        return value[0] if unbatched else value
    return dict(coefficients=output(best_coefficients), pose=output(pose),
        joints=output(joints), width=output(width), beta=output(beta),
        target_width=output(targets), initial_joints=output(initial_joints[:, 0]),
        diagnostics=per_sequence, settings=asdict(settings),
        temporal_regularization=dict(mode="physical_time" if dt is not None else "legacy_per_step",
            reference_dt_s=reference_dt_s if dt is not None else None,
            source_clock_provided=dt is not None),
        timing=dict(optimization_seconds=elapsed, iterations=iterations, batch_size=b,
                    frames_per_sequence=t, device="cpu", threads=torch.get_num_threads(),
                    includes_model_load=False, includes_full_mesh_render=False),
        objective_terms=last_terms,
        limitations="Aperture alone is underdetermined; bounded PCA/temporal priors do not certify contact or collision-free anatomy")
