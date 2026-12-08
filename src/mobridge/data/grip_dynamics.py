"""CPU-only grip-target construction and selective dynamics projection.

Opening values are canonical 0..1 states, not model [-1,1] coordinates. This
module does not read files, tune thresholds, or decide when to apply projection.
"""
from __future__ import annotations

import numpy as np


def _grip(value, name):
    result = np.asarray(value, np.float64)
    if result.ndim != 2 or result.shape[1] != 2 or len(result) < 1:
        raise ValueError(f"{name} must have shape [T>=1,2]")
    return result


def _mask(value, shape, name):
    result = np.asarray(value, bool)
    if result.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    return result


def _anchor(value, name):
    result = np.asarray(value, np.float64)
    if result.shape != (2,):
        raise ValueError(f"{name} must have shape [2]")
    return result


def continuous_remaining_ratio(
    source_grip,
    valid,
    target_initial,
    source_initial=None,
    *,
    target_initial_valid=None,
    source_initial_valid=None,
    deadband=.02,
    min_remaining=.05,
):
    """Fixed-anchor transfer with a continuous, endpoint-preserving deadzone.

    For d=x[t]-x0 and remaining b=(1-x0) when opening, or x0 when closing:
    r=sign(d)*max(|d|-deadband,0)/(b-deadband) outside the deadzone, else 0.
    An admitted motion still requires b>=min_remaining. Moving branches have
    b>deadband automatically for canonical inputs; no epsilon-denominator
    substitution changes their semantics. At |d|=deadband the ratio is zero;
    at the branch endpoint it reaches +/-1, provided that endpoint is outside
    the deadzone and the branch passes min_remaining.

    Every t uses the same x0/y0, never the previous mapped sample. Frame zero
    is the valid target anchor independently of source-anchor validity, as in
    the original cross-pair audit. Inputs must include the source anchor as
    frame zero; explicit source_initial is checked against that frame when
    both are valid. Missing values remain NaN with validity false.
    """
    x = _grip(source_grip, "source_grip")
    observed_valid = _mask(valid, x.shape, "valid") & np.isfinite(x) & (x >= 0) & (x <= 1)
    x0 = _anchor(x[0] if source_initial is None else source_initial, "source_initial")
    y0 = _anchor(target_initial, "target_initial")
    if not np.isfinite([deadband, min_remaining]).all() or not 0 <= deadband < 1 or not 0 <= min_remaining <= 1:
        raise ValueError("Require 0<=deadband<1 and 0<=min_remaining<=1")
    av = observed_valid[0].copy() if source_initial_valid is None else _mask(source_initial_valid, (2,), "source_initial_valid")
    av = av & np.isfinite(x0) & (x0 >= 0) & (x0 <= 1)
    bv = np.ones(2, bool) if target_initial_valid is None else _mask(target_initial_valid, (2,), "target_initial_valid")
    bv = bv & np.isfinite(y0) & (y0 >= 0) & (y0 <= 1)
    comparable = av & observed_valid[0]
    if np.any(np.abs(x0[comparable] - x[0, comparable]) > 1e-12):
        raise ValueError("source_initial must match source frame zero")
    sv = observed_valid & av
    delta = x - x0
    # Compare against the anchor +/- threshold directly: this avoids turning
    # an exactly represented boundary into tiny motion after subtraction.
    opening = sv & (x > x0 + deadband)
    closing = sv & (x < x0 - deadband)
    no_change = sv & ~opening & ~closing
    moving = opening | closing
    remaining = np.where(opening, 1 - x0, np.where(closing, x0, 0.))
    insufficient = moving & (remaining < min_remaining)
    admitted = moving & ~insufficient
    ratio = np.full(x.shape, np.nan)
    ratio[no_change] = 0.
    numerator = np.sign(delta) * np.maximum(np.abs(delta) - deadband, 0.)
    np.divide(numerator, remaining - deadband, out=ratio, where=admitted)
    output_valid = sv & ~insufficient & bv
    mapped = np.where(ratio >= 0, y0 + ratio * (1 - y0), y0 + ratio * y0)
    target = np.where(output_valid, mapped, np.nan)
    output_valid[0] = bv
    target[0] = np.where(bv, y0, np.nan)
    return dict(
        target_grip=target, valid=output_valid, ratio=ratio,
        remaining=np.where(sv, remaining, np.nan),
        deadband_applied=no_change & (delta != 0), insufficient_remaining=insufficient,
        metadata=dict(protocol="continuous-fixed-anchor-remaining-ratio-v1", deadband=float(deadband),
                      min_remaining=float(min_remaining), recursive=False,
                      warning="Statistical/actuator opening scales are not calibrated physical aperture limits."),
    )


def _dynamics(value, dt):
    speed = np.diff(value) / dt
    acceleration = np.diff(value, n=2) / dt ** 2
    return dict(max_speed=float(np.max(np.abs(speed))) if len(speed) else 0.,
                max_acceleration=float(np.max(np.abs(acceleration))) if len(acceleration) else 0.,
                speed_samples=len(speed), acceleration_samples=len(acceleration))


def _violations(value, dt, vmax, amax, anchor):
    dynamics = _dynamics(value, dt)
    return dict(range=max(0., -float(np.min(value)), float(np.max(value)) - 1.),
                anchor=abs(float(value[0]) - float(anchor)),
                speed=max(0., dynamics["max_speed"] - vmax),
                acceleration=max(0., dynamics["max_acceleration"] - amax))


def _segments(valid):
    edges = np.diff(np.r_[False, valid, False].astype(np.int8))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def constrain_grip(grip, valid, dt, vmax, amax, *, tolerance=1e-7):
    """Closest-L2 canonical trajectory under range/speed/acceleration bounds.

    dt is a positive scalar in seconds; vmax and amax are finite nonnegative
    scalar bounds in canonical opening/s and opening/s^2. Hands and contiguous
    valid segments are solved independently. Each segment's first sample is
    fixed exactly to its *original* value, including segments after a missing
    span. No velocity is presumed across gaps or before a segment.

    Feasible sequences bypass the solver and are copied exactly. Otherwise a
    strictly convex quadratic objective is solved using SciPy SLSQP with
    analytic objective gradients and linear difference constraints. The
    result must converge and independently satisfy every constraint within
    tolerance (same units as each reported constraint). Failure raises; there
    is no clipping/reversion fallback or post-solver feasibility repair.
    Invalid input samples become NaN, and no invalid span is bridged.
    """
    from scipy.optimize import Bounds, LinearConstraint, minimize

    original = _grip(grip, "grip")
    mask = _mask(valid, original.shape, "valid") & np.isfinite(original)
    parameters = (dt, vmax, amax, tolerance)
    if any(np.ndim(x) != 0 for x in parameters) or not np.isfinite(parameters).all():
        raise ValueError("dt, vmax, amax and tolerance must be finite scalars")
    dt, vmax, amax, tolerance = map(float, parameters)
    if dt <= 0 or vmax < 0 or amax < 0 or not 0 < tolerance <= 1e-5:
        raise ValueError("Require dt>0, vmax/amax>=0, and 0<tolerance<=1e-5")
    output = np.where(mask, original, np.nan).copy()
    reports = []
    for hand in (0, 1):
        for start, stop in _segments(mask[:, hand]):
            observed = original[start:stop, hand].copy()
            anchor = float(observed[0])
            if not 0 <= anchor <= 1:
                raise ValueError(f"Segment anchor outside canonical range: hand={hand} frame={start}")
            before = _dynamics(observed, dt)
            violation_before = _violations(observed, dt, vmax, amax, anchor)
            feasible = max(violation_before.values()) <= tolerance
            iterations = 0
            if feasible:
                solved = observed.copy()
                status = "exact_bypass"
            elif vmax == 0:
                # Zero speed and a fixed anchor admit exactly one sequence.
                # This analytic optimum avoids redundant equality constraints
                # (D1=0 already implies D2=0) in the generic QP solver.
                solved = np.full_like(observed, anchor)
                status = "analytic_zero_speed"
            else:
                n = len(observed)
                # First variable is excluded from optimization, so its equality
                # constraint remains exact and cannot drift with solver tolerances.
                eye = np.eye(n)
                d1 = np.diff(eye, axis=0)
                d2 = np.diff(eye, n=2, axis=0)
                matrix = np.concatenate((d1, d2), axis=0)
                limits = np.r_[np.full(n - 1, vmax * dt), np.full(max(n - 2, 0), amax * dt ** 2)]
                offset = matrix[:, 0] * anchor
                constraint = LinearConstraint(matrix[:, 1:], -limits - offset, limits - offset)
                target = observed[1:]

                def objective(values):
                    error = values - target
                    return .5 * float(error @ error)

                optimization = minimize(objective, np.full(n - 1, anchor), jac=lambda x: x - target,
                    method="SLSQP", bounds=Bounds(np.zeros(n - 1), np.ones(n - 1)),
                    constraints=[constraint], options=dict(ftol=1e-12, maxiter=2000, disp=False))
                if not optimization.success:
                    raise RuntimeError(f"Grip QP failed: hand={hand}, segment=[{start},{stop}), {optimization.message}")
                solved = np.r_[anchor, optimization.x]
                if solved.shape != observed.shape or not np.isfinite(solved).all():
                    raise RuntimeError("Grip QP returned malformed/nonfinite values")
                status, iterations = "slsqp_converged", int(optimization.nit)
            violation_after = _violations(solved, dt, vmax, amax, anchor)
            if max(violation_after.values()) > tolerance:
                raise RuntimeError(f"Grip QP constraint verification failed: hand={hand}, segment=[{start},{stop}), {violation_after}")
            output[start:stop, hand] = solved
            difference = np.abs(solved - observed)
            reports.append(dict(
                hand="left" if hand == 0 else "right", start=int(start), stop=int(stop),
                samples=int(stop - start), anchor_frame=int(start), anchor_value=anchor,
                anchor_policy="original first valid value of this contiguous segment; no cross-gap velocity",
                exact_bypass=bool(feasible), exactly_equal=bool(np.array_equal(solved, observed)),
                solver=status, iterations=iterations,
                modified_count=int((difference > tolerance).sum()),
                modified_fraction=float((difference > tolerance).mean()),
                mae=float(difference.mean()), max_change=float(difference.max()),
                objective_half_squared_error=.5 * float(difference @ difference),
                before=before, after=_dynamics(solved, dt),
                constraint_violation_before=violation_before, constraint_violation_after=violation_after,
            ))
    delta = np.abs(output[mask] - original[mask])
    return dict(
        grip=output, valid=mask,
        report=dict(
            protocol="per-segment-closest-l2-grip-dynamics-v1", solver="scipy-slsqp",
            dt=dt, vmax=vmax, amax=amax, tolerance=tolerance,
            modification_tolerance=tolerance,
            valid_samples=int(mask.sum()), invalid_samples=int((~mask).sum()),
            modified_count=int((delta > tolerance).sum()),
            modified_fraction=float((delta > tolerance).mean()) if len(delta) else None,
            mae=float(delta.mean()) if len(delta) else None,
            max_change=float(delta.max()) if len(delta) else None,
            exact_bypass_segments=sum(item["exact_bypass"] for item in reports),
            segment_count=len(reports), segments=reports,
            max_speed_before=max((item["before"]["max_speed"] for item in reports), default=0.),
            max_speed_after=max((item["after"]["max_speed"] for item in reports), default=0.),
            max_acceleration_before=max((item["before"]["max_acceleration"] for item in reports), default=0.),
            max_acceleration_after=max((item["after"]["max_acceleration"] for item in reports), default=0.),
            warning="Bounds are externally chosen engineering constraints, not validated robot bandwidth or timing correction.",
        ),
    )
