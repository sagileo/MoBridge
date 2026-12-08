"""CPU pseudo labels for the opt-in hybrid reference-reuse objective.

Human-to-human composes JointControlVideo local SO(3), projects to PCA30,
screens it, and anchors that projected hand to the source-relative TCP.
Robot-to-human solves only the scalar aperture with the existing bounded PCA
solver. Neither path claims anatomical limits or collision-free retargeting.
No future target annotations, RGB, GPU, or trainable model is used here.
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
import torch

from .mano_opening_retarget import OpeningRetargetSettings, solve_opening_sequence
from .hand_retarget import compose_relative_pose, mixed_mcp_gauge
from .shared_tcp_hand import rotation_6d_to_matrix
from .shared_tcp_mano import get_mano_decoder
from .shared_tcp_mano_mcp import TCP_FRAME_PROTOCOL


PROTOCOL = "shared_tcp_mano_hybrid_reference_cross_v1"
HUMAN_RETARGET_PROTOCOL = "pca30_then_strict_source_tcp_v1"
DEFAULTS = dict(pca_max_rotation_error_deg=5., pca_max_keypoint_error_m=.005,
                wrist_smoothing_sigma_frames=.8, opening_steps=240,
                opening_width_tolerance_m=.002, opening_direction_tolerance_deg=30.)


def options_with_defaults(options=None):
    options = dict(options or {})
    unknown = set(options) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown hybrid cross label options: {sorted(unknown)}")
    result = dict(DEFAULTS, **options)
    if any(not math.isfinite(float(value)) or float(value) <= 0 for value in result.values()):
        raise ValueError("Hybrid cross label settings must be positive and finite")
    if int(result["opening_steps"]) != result["opening_steps"]:
        raise ValueError("opening_steps must be an integer")
    return result


def _np(value):
    if torch.is_tensor(value):
        if value.device.type != "cpu":
            raise ValueError("Hybrid cross labels are CPU-only")
        return value.detach().numpy()
    return np.asarray(value)


def _rotation(value):
    rotation, valid = rotation_6d_to_matrix(torch.as_tensor(value, dtype=torch.float64))
    if not bool(valid.all()):
        raise ValueError("Invalid valid-slot TCP rotation6d")
    return rotation.numpy()


def _six(rotation):
    # Training convention: first two *columns*, consecutively stored.
    return np.asarray(rotation)[..., :, :2].swapaxes(-1, -2).reshape(-1, 6)


def _decode(model, coefficients, beta, *, pose=None):
    coefficients = np.asarray(coefficients, np.float32)
    beta = np.asarray(beta, np.float32)
    if model.mean.device.type != "cpu":
        raise ValueError("Hybrid cross MANO decoder must remain on CPU")
    with torch.no_grad():
        theta = model.mean + torch.from_numpy(coefficients) @ model.basis if pose is None else torch.as_tensor(pose, dtype=torch.float32)
        joints = model(torch.as_tensor(beta, dtype=torch.float32)[None].expand(len(theta), -1),
                       theta, theta.new_zeros(len(theta), 3))
    return theta.numpy().astype(np.float64), joints.numpy().astype(np.float64)


def axis_angle_branch_jumps(pose):
    """Count numerical log-branch flips, not anatomical or velocity limits.

    A joint's adjacent axis-angle vectors differ by >pi radians while their
    actual SO(3) distance is <pi/2. For example +179 to -179 degrees has a
    358-degree coordinate jump but only a 2-degree physical change. Large
    physical changes alone are not rejected by this technical screen.
    """
    value = np.asarray(pose, np.float64)
    if value.ndim != 2 or value.shape[1] != 45 or not np.isfinite(value).all():
        raise ValueError("Finite full45 pose sequence required")
    if len(value) < 2:
        return 0
    vectors = value.reshape(-1, 15, 3)
    rotations = Rotation.from_rotvec(vectors.reshape(-1, 3)).as_matrix().reshape(-1, 15, 3, 3)
    delta = rotations[:-1].swapaxes(-1, -2) @ rotations[1:]
    physical = Rotation.from_matrix(delta.reshape(-1, 3, 3)).magnitude().reshape(-1, 15)
    coordinate = np.linalg.norm(np.diff(vectors, axis=0), axis=-1)
    return int(((coordinate > np.pi) & (physical < np.pi / 2)).sum())


def project_pose_pca30(model, pose, beta, initial_coefficients, *, options=None):
    """Explicit approximate projection, distinct from strict cache recovery.

    The initial coefficient vector remains exact. Errors compare joint SO(3)
    and wrist-centered MANO joints against the full45 composition; no hidden
    rigid fitting reduces those errors. This gate is not an anatomy test.
    """
    options = options_with_defaults(options)
    pose = np.asarray(pose, np.float64)
    mean, basis = model.mean.numpy().astype(np.float64), model.basis.numpy().astype(np.float64)
    if pose.ndim != 2 or pose.shape[1] != 45 or not np.isfinite(pose).all():
        raise ValueError("Finite full45 pose sequence required")
    source_jumps = axis_angle_branch_jumps(pose)
    if source_jumps:
        return dict(passed=False, reason="axis_angle_branch_jump",
                    composed_axis_angle_branch_jumps=source_jumps,
                    projected_axis_angle_branch_jumps=0)
    coefficients = ((pose - mean) @ np.linalg.pinv(basis)).astype(np.float32)
    coefficients[0] = np.asarray(initial_coefficients, np.float32)
    projected, joints = _decode(model, coefficients, beta)
    projected_jumps = axis_angle_branch_jumps(projected)
    if projected_jumps:
        return dict(passed=False, reason="axis_angle_branch_jump",
                    composed_axis_angle_branch_jumps=0,
                    projected_axis_angle_branch_jumps=projected_jumps)
    _, exact = _decode(model, coefficients, beta, pose=pose)
    desired_r = Rotation.from_rotvec(pose.reshape(-1, 3)).as_matrix()
    actual_r = Rotation.from_rotvec(projected.reshape(-1, 3)).as_matrix()
    angle = np.rad2deg(Rotation.from_matrix(desired_r.swapaxes(-1, -2) @ actual_r).magnitude())
    error = np.linalg.norm((joints-joints[:, :1])-(exact-exact[:, :1]), axis=-1)
    metrics = dict(pca_rotation_max_deg=float(angle.max(initial=0)),
                   pca_keypoint_max_m=float(error.max(initial=0)))
    passed = (metrics["pca_rotation_max_deg"] <= options["pca_max_rotation_error_deg"]
              and metrics["pca_keypoint_max_m"] <= options["pca_max_keypoint_error_m"])
    return dict(coefficients=coefficients, pose=projected, joints=joints, passed=passed, **metrics)


def _initial(sample, side):
    """Only initial target state; never inspect its action trajectory."""
    s = 0 if side == "left" else 1
    raw = _np(sample["proprio_raw"])[0]
    mask = _np(sample["proprio_mask"])[0].astype(bool)
    confidence = _np(sample.get("proprio_confidence", sample["proprio_mask"]))[0]
    tcp, pose = slice(10*s, 10*s+9), slice(20+30*s, 50+30*s)
    beta = slice(80+10*s, 90+10*s)
    valid = bool(mask[tcp].all() and mask[pose].all() and mask[beta].all()
                 and raw[100+s] > .5 and np.isfinite(raw[np.r_[np.arange(tcp.start,tcp.stop),
                     np.arange(pose.start,pose.stop), np.arange(beta.start,beta.stop)]]).all())
    if not valid or not bool(_np(sample["frame_times_valid"])[0]):
        return None
    rotation, valid_rotation = rotation_6d_to_matrix(torch.as_tensor(raw[10*s+3:10*s+9]))
    if not bool(valid_rotation):
        return None
    return dict(position=raw[10*s:10*s+3].astype(np.float64),
                rotation=rotation.numpy().astype(np.float64),
                coefficients=raw[pose].copy(), beta=raw[beta].copy(),
                confidence=float(min(confidence[tcp].min(), confidence[pose].min(), confidence[beta].min())))


def _place(model, coefficients, initial, side, *, delta=None):
    pose, local = _decode(model, coefficients, initial["beta"])
    gauge = mixed_mcp_gauge(local, side)
    if not np.asarray(gauge["valid"]).all():
        return None
    position = np.repeat(initial["position"][None], len(local), 0)
    rotation = np.repeat(initial["rotation"][None], len(local), 0)
    if delta is not None:
        position[1:] += delta[:, :3]
        rotation[1:] = _rotation(delta[:, 3:9]) @ initial["rotation"]
    root = rotation @ gauge["rotation"].swapaxes(-1, -2)
    points = (local-gauge["position"][:, None]) @ root.swapaxes(-1, -2) + position[:, None]
    return dict(pose=pose, local=local, points=points, root=root, gauge=gauge)


def jointcontrol_target(source, target, side, decoder, *, frames, options=None,
                        tcp_placement="strict_source"):
    """Project local pose first, then place it using source-relative TCP.

    ``wrist_relative`` is the historical rule, retained only for explicit
    sanity-check comparisons. Training uses the strict default. Both paths
    share local PCA30 coefficients and projection admission thresholds.
    """
    if tcp_placement not in ("strict_source", "wrist_relative"):
        raise ValueError(f"Unknown human TCP placement: {tcp_placement}")
    options = options_with_defaults(options)
    a, b = _initial(source, side), _initial(target, side)
    if a is None or b is None:
        return dict(passed=False, reason="missing_initial_hand")
    s = 0 if side == "left" else 1
    raw, mask = _np(source["actions_raw"]), _np(source["action_valid_mask"]).astype(bool)
    block, pca = slice(10*s, 10*s+9), slice(20+30*s, 50+30*s)
    if not (mask[:frames-1, block].all() and mask[:frames-1, pca].all()):
        return dict(passed=False, reason="source_hand_trajectory_missing")
    c = np.concatenate((a["coefficients"][None], raw[:frames-1, pca]), 0)
    model = decoder.models[side]
    source_hand = _place(model, c, a, side, delta=raw[:frames-1, block])
    target_hand = _place(model, b["coefficients"][None], b, side)
    if source_hand is None or target_hand is None:
        return dict(passed=False, reason="degenerate_mcp_frame")
    full = compose_relative_pose(source_hand["pose"], target_hand["pose"][0])
    projected = project_pose_pca30(model, full, b["beta"], b["coefficients"], options=options)
    if not projected["passed"]:
        return dict(projected, passed=False, reason=projected.get("reason", "pca30_projection_error"))
    source_points, target0 = source_hand["points"], target_hand["points"][0]
    local = projected["joints"]
    if tcp_placement == "strict_source":
        local_gauge = mixed_mcp_gauge(local, side)
        if not np.asarray(local_gauge["valid"]).all():
            return dict(passed=False, reason="retargeted_mcp_degenerate")
        # Crucially use the *projected* hand's TCP, not the full45 composition.
        # No smoothing, scale change, or target wrist rotation changes delta TCP.
        tcp = raw[:frames-1, block].copy()
        position = np.repeat(b["position"][None], frames, axis=0)
        position[1:] += tcp[:, :3]
        rotation = np.repeat(b["rotation"][None], frames, axis=0)
        rotation[1:] = _rotation(tcp[:, 3:9]) @ b["rotation"]
        roots = rotation @ local_gauge["rotation"].swapaxes(-1,-2)
        placed = (local-local_gauge["position"][:,None]) @ roots.swapaxes(-1,-2) + position[:,None]
        scale = 1.
    else:
        smooth = gaussian_filter1d(source_points, options["wrist_smoothing_sigma_frames"], axis=0, mode="nearest")
        mcp = [5, 9, 13, 17]
        source_length = np.median(np.linalg.norm(smooth[0,mcp]-smooth[0,0],axis=-1))
        target_length = np.median(np.linalg.norm(target0[mcp]-target0[0],axis=-1))
        if min(source_length,target_length) < 1e-6:
            return dict(passed=False, reason="degenerate_palm_length")
        scale = float(np.clip(target_length/source_length, .5, 2.))
        wrist = target0[0]+scale*(smooth[:,0]-smooth[0,0])
        roots = target_hand["root"][0] @ (source_hand["root"][0].T @ source_hand["root"])
        placed = (local-local[:, :1]) @ roots.swapaxes(-1,-2) + wrist[:,None]
    gauge = mixed_mcp_gauge(placed, side)
    if not np.asarray(gauge["valid"]).all():
        return dict(passed=False, reason="retargeted_mcp_degenerate")
    # Derive labels from the *projected* hand so TCP and pose decode together.
    if tcp_placement == "wrist_relative":
        tcp = np.concatenate((gauge["position"][1:]-b["position"],
                              _six(gauge["rotation"][1:] @ b["rotation"].T)), -1)
    conf = _np(source.get("action_confidence", source["action_valid_mask"]))
    weight = np.minimum(conf[:frames-1,block].min(-1), conf[:frames-1,pca].min(-1))
    weight = np.minimum(weight, min(a["confidence"],b["confidence"]))
    return dict(passed=True, tcp=tcp, coefficients=projected["coefficients"][1:],
                confidence=weight, wrist_scale=scale, tcp_placement=tcp_placement,
                pca_rotation_max_deg=projected["pca_rotation_max_deg"],
                pca_keypoint_max_m=projected["pca_keypoint_max_m"],
                first_keypoint_error_m=float(np.linalg.norm(placed[0]-target0,axis=-1).max()))


def enrich_hybrid_rows(samples, indices, targets, rows, selected, protocol, *, decoder=None):
    """In-place populate newly allocated pseudo-label rows, never self samples.

    Missing/failed target hands lose both their cross TCP and MANO supervision;
    rows remain in fixed K. Opening optimizations are batched per anatomical
    side (and prefix length), no expensive retry, no cross camera target.
    """
    from mobridge.data.grip_dynamics import continuous_remaining_ratio
    from mobridge.data.cross_pair import PAYLOAD_KEY
    from mobridge.core.shared_tcp_hand import HUMAN_SOURCES as HUMANS
    started = time.perf_counter()
    settings = options_with_defaults(protocol["hybrid_options"])
    if protocol.get("human_retarget_protocol") != HUMAN_RETARGET_PROTOCOL:
        raise ValueError("Cross human retarget protocol changed; rebuild runtime cross contract before training")
    contract = protocol["self_data_contract"]
    if contract.get("tcp_frame_protocol") != TCP_FRAME_PROTOCOL:
        raise ValueError("Hybrid cross labels require mixed-MCP self targets")
    human_targets = [k for k,j in enumerate(targets) if samples[int(j)]["source"] in HUMANS and selected[k]]
    diagnostics = []
    if not human_targets:
        return dict(label_seconds=time.perf_counter()-started, opening_solver_seconds=0., attempted_hands=0, passed_hands=0,
                    rejected_hands=0, records=[])
    if decoder is None:
        decoder = get_mano_decoder(contract["mano_model_dir"], contract["mano_smplx_package"],
                                   expected_models=contract["mano_models"])
    pending = {}
    attempted, passed = 0, 0

    def record(k, side, result):
        nonlocal passed
        s = 0 if side == "left" else 1
        row = rows[k]
        tcp, pose = slice(10*s,10*s+9), slice(20+30*s,50+30*s)
        if result["passed"]:
            n = len(result["coefficients"])
            row["actions_raw"][:n,tcp] = result["tcp"]
            row["actions_raw"][:n,pose] = result["coefficients"]
            row["action_valid_mask"][:n,tcp] = True
            row["action_valid_mask"][:n,pose] = True
            row["action_confidence"][:n,tcp] = result["confidence"][:,None]
            row["action_confidence"][:n,pose] = result["confidence"][:,None]
            passed += 1
        diagnostics.append(dict(row=k,side=side,**{name:value for name,value in result.items()
            if name not in {"tcp","coefficients","confidence","pose","joints"}}))

    for k in human_targets:
        i,j = int(indices[k]),int(targets[k])
        source,target,row = samples[i],samples[j],rows[k]
        time_valid = np.logical_and.accumulate(_np(source["frame_times_valid"]).astype(bool))
        frames = int(time_valid.sum())
        for s,side in enumerate(("left","right")):
            attempted += 1
            tcp,pose = slice(10*s,10*s+9),slice(20+30*s,50+30*s)
            # Human-target supervision is admitted as a coherent hand only.
            for key in ("actions_raw","action_valid_mask","action_confidence"):
                row[key][:,tcp] = 0
                row[key][:,pose] = 0
            if frames < 2:
                record(k,side,dict(passed=False,reason="no_valid_future_clock")); continue
            if source["source"] in HUMANS:
                record(k,side,jointcontrol_target(source,target,side,decoder,frames=frames,options=settings)); continue
            initial = _initial(target,side)
            source_valid = _np(source["action_valid_mask"])[:frames-1,tcp]
            if initial is None or not source_valid.all():
                record(k,side,dict(passed=False,reason="missing_target_hand_or_source_tcp")); continue
            local = _place(decoder.models[side],initial["coefficients"][None],initial,side)
            if local is None:
                record(k,side,dict(passed=False,reason="degenerate_initial_mcp")); continue
            width0 = float(local["gauge"]["opening"][0])
            bounds = protocol["opening"][target["source"]]
            low, high = float(bounds["low_m"][s]),float(bounds["high_m"][s])
            if width0 <= 1e-6 or not low <= width0 <= high:
                record(k,side,dict(passed=False,reason="initial_mano_aperture_outside_canonical_bounds")); continue
            ap,bp = source[PAYLOAD_KEY],target[PAYLOAD_KEY]
            y0 = np.zeros(2); y0[s] = (width0-low)/(high-low)
            yvalid = np.zeros(2,bool); yvalid[s] = True
            mapped = continuous_remaining_ratio(np.asarray(ap["grip"])[:frames],
                np.asarray(ap["grip_valid"])[:frames],y0,target_initial_valid=yvalid,
                deadband=protocol["deadband"],min_remaining=protocol["min_remaining"])
            if not mapped["valid"][:,s].all():
                record(k,side,dict(passed=False,reason="invalid_remaining_aperture")); continue
            width = low+mapped["target_grip"][:,s]*(high-low)
            width[0] = width0
            # Require observed target opening/pose confidence; no fabricated
            # confidence 1 for fitted future hands.
            if not np.asarray(bp["grip_valid"])[0,s]:
                record(k,side,dict(passed=False,reason="target_opening_missing")); continue
            confidence = np.minimum(np.asarray(ap["grip_confidence"])[1:frames,s],
                                    np.asarray(ap["grip_confidence"])[0,s])
            confidence = np.minimum(confidence,min(initial["confidence"],float(bp["grip_confidence"][0,s])))
            source_conf = _np(source.get("action_confidence",source["action_valid_mask"]))[:frames-1,tcp].min(-1)
            confidence = np.minimum(confidence,source_conf)
            pending.setdefault((side,frames),[]).append(dict(row=k,initial=initial,width=width,
                time=_np(source["frame_times_sec"])[:frames],confidence=confidence,
                tcp=_np(source["actions_raw"])[:frames-1,tcp].copy()))
    opening_settings = OpeningRetargetSettings(steps=int(settings["opening_steps"]),
        width_success_tolerance_m=settings["opening_width_tolerance_m"],
        direction_success_tolerance_degrees=settings["opening_direction_tolerance_deg"])
    solver_seconds = 0.
    for (side,_frames),jobs in pending.items():
        # DataLoader workers already use one torch thread. Explicit enable_grad
        # confines autograd to tiny CPU PCA variables, never model parameters.
        with torch.enable_grad():
            fitted = solve_opening_sequence(decoder.models[side],
                np.stack([job["initial"]["coefficients"] for job in jobs]),
                np.stack([job["initial"]["beta"] for job in jobs]),np.stack([job["width"] for job in jobs]),
                settings=opening_settings,time_seconds=np.stack([job["time"] for job in jobs]))
        solver_seconds += fitted["timing"]["optimization_seconds"]
        coefficients = fitted["coefficients"].numpy()
        for n,job in enumerate(jobs):
            diag = fitted["diagnostics"][n]
            result = dict(passed=bool(diag["retarget_tolerance_pass"]),
                reason=None if diag["retarget_tolerance_pass"] else "opening_fit_tolerance",
                tcp=job["tcp"],coefficients=coefficients[n,1:],confidence=job["confidence"],
                opening_width_max_mm=diag["width_max_mm"],
                opening_direction_max_deg=diag["direction_max_degrees"])
            record(job["row"],side,result)
    return dict(label_seconds=time.perf_counter()-started,opening_solver_seconds=solver_seconds,
                attempted_hands=attempted,passed_hands=passed,rejected_hands=attempted-passed,
                records=diagnostics,anatomical_limits_checked=False,self_collision_checked=False)
