"""Independent motion/camera numerical masks over one full-RGB VFM pass.

TCP rectangles use pixel (x, y) centers on the body-mask grid. SAM hand masks
only provide sampling anchors; they never substitute for missing TCP centers.
Geometry is deterministic worker work. Random draws stay on checkpointed CPU
torch RNG, and neither the input features nor native Wan targets are mutated.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .motion_featuremask import temporal_groups


def _inputs(body, hand, centers, center_valid, image_is_pad):
    body = torch.as_tensor(body).detach().cpu().bool()
    hand = torch.as_tensor(hand).detach().cpu().bool()
    centers = torch.as_tensor(centers).detach().cpu().double()
    center_valid = torch.as_tensor(center_valid).detach().cpu().bool()
    if body.ndim != 4 or hand.shape != body.shape or min(body.shape) < 1:
        raise ValueError("Body/hand masks must have equal nonempty [B,T,H,W] shape")
    b, t, _, _ = body.shape
    if centers.ndim != 4 or centers.shape[:2] != (b, t) or centers.shape[-1] != 2:
        raise ValueError("TCP centers must have [B,T,K,2] pixel-xy shape")
    if center_valid.shape != centers.shape[:-1]:
        raise ValueError("TCP center validity must have [B,T,K] shape")
    valid = (torch.ones(b, t, dtype=torch.bool, device="cpu") if image_is_pad is None
             else ~torch.as_tensor(image_is_pad).detach().cpu().bool())
    if valid.shape != (b, t):
        raise ValueError("image_is_pad must match mask time axis")
    return body, hand & body, centers, center_valid, valid


def _parameters(h, w, rectangle_fraction, sigma, floor, block_size):
    if (not isinstance(block_size, int) or block_size <= 0 or h % block_size or w % block_size
            or not 0 <= rectangle_fraction <= 1 or not math.isfinite(sigma) or not sigma > 0
            or not 0 < floor <= 1):
        raise ValueError("Invalid dual featuremask geometry parameters")
    return np.asarray([rectangle_fraction, sigma, floor, block_size], np.float64)


def _rectangles(centers, center_valid, eligible, height, width, fraction):
    """Union centered boxes; offscreen centers are skipped, not edge-clamped.

    Each box has fraction*width by fraction*height extent. Pixel centers lie
    at integer coordinates; a half-open continuous box determines membership.
    """
    centers, center_valid = centers.numpy(), center_valid.numpy()
    in_frame = (center_valid & np.isfinite(centers).all(-1)
                & (centers[..., 0] >= 0) & (centers[..., 0] < width)
                & (centers[..., 1] >= 0) & (centers[..., 1] < height))
    result = np.zeros((*eligible.shape, height, width), bool)
    if fraction:
        for batch, frame, index in np.argwhere(in_frame & eligible[:, :, None]):
            x, y = centers[batch, frame, index]
            x0, x1 = max(0, math.ceil(x - width * fraction / 2)), min(width, math.ceil(x + width * fraction / 2))
            y0, y1 = max(0, math.ceil(y - height * fraction / 2)), min(height, math.ceil(y + height * fraction / 2))
            result[batch, frame, y0:y1, x0:x1] = True
    return result, in_frame


def _footprint_geometry(body, rectangle_drop, background, valid, rows, cols, block_size):
    """Sparse exact adaptive-pooling footprints, indexed by fixed random blocks.

    Integer pixel counts preserve the >=50% rule exactly. Storing only the
    blocks intersecting a token avoids a dense [tokens, all_blocks] matrix.
    Every result has a batch axis for the existing NumPy geometry collator.
    """
    b, t, h, w = body.shape
    if not 0 < rows <= h or not 0 < cols <= w:
        raise ValueError("Invalid dual featuremask token grid")
    bounds = []
    for row in range(rows):
        y0, y1 = row * h // rows, math.ceil((row + 1) * h / rows)
        for col in range(cols):
            x0, x1 = col * w // cols, math.ceil((col + 1) * w / cols)
            blocks = [(by, bx) for by in range(y0 // block_size, (y1 - 1) // block_size + 1)
                      for bx in range(x0 // block_size, (x1 - 1) // block_size + 1)]
            bounds.append((row, col, y0, y1, x0, x1, blocks))
    slots = max(len(item[-1]) for item in bounds)
    body_overlap = np.zeros((b, t, rows, cols), bool)
    rectangle_counts = np.zeros((b, t, rows, cols), np.int32)
    background_counts = np.zeros((b, t, rows, cols, slots), np.int32)
    block_indices = np.zeros((b, rows, cols, slots), np.int64)
    areas = np.zeros((b, rows, cols), np.int32)
    for row, col, y0, y1, x0, x1, blocks in bounds:
        body_overlap[:, :, row, col] = body[:, :, y0:y1, x0:x1].any((2, 3)) & valid
        rectangle_counts[:, :, row, col] = rectangle_drop[:, :, y0:y1, x0:x1].sum((2, 3))
        areas[:, row, col] = (y1 - y0) * (x1 - x0)
        for slot, (by, bx) in enumerate(blocks):
            iy0, iy1 = max(y0, by * block_size), min(y1, (by + 1) * block_size)
            ix0, ix1 = max(x0, bx * block_size), min(x1, (bx + 1) * block_size)
            block_indices[:, row, col, slot] = by * (w // block_size) + bx
            background_counts[:, :, row, col, slot] = background[:, :, iy0:iy1, ix0:ix1].sum((2, 3))
    suffix = f"{rows}_{cols}"
    return {f"body_overlap_{suffix}": body_overlap,
            f"rectangle_counts_{suffix}": rectangle_counts,
            f"background_counts_{suffix}": background_counts,
            f"block_indices_{suffix}": block_indices,
            f"area_{suffix}": areas}


def prepare_dual_mask_geometry(body, hand, centers, center_valid, *, image_is_pad=None,
                               rectangle_fraction=.3, sigma=38.4, floor=.2,
                               block_size=16, spatial_sizes=()):
    """Prepare NumPy-only CPU geometry without consuming torch/NumPy RNG.

    ``rectangle_fraction`` scales each box's width and height independently.
    Body masks already include the SAM guard band; this does not dilate again.
    """
    from scipy.ndimage import distance_transform_edt

    body, hand, centers, center_valid, valid = _inputs(body, hand, centers, center_valid, image_is_pad)
    b, t, h, w = body.shape
    parameters = _parameters(h, w, rectangle_fraction, sigma, floor, block_size)
    present, hand_present = body.flatten(2).any(-1), hand.flatten(2).any(-1)
    eligible = (present & valid).numpy()
    rectangle, centers_in_frame = _rectangles(centers, center_valid, eligible, h, w, rectangle_fraction)
    body_np, hand_np = body.numpy(), hand.numpy()
    background = (~body_np) & ~rectangle & eligible[:, :, None, None]
    weights, block_counts, block_weights = [], [], []
    block_shape = (h // block_size, block_size, w // block_size, block_size)
    for i in range(b):
        distance = np.stack([distance_transform_edt(~mask) if mask.any()
                             else np.full((h, w), np.inf) for mask in hand_np[i]])
        frame_weights = floor + (1 - floor) * np.exp(-distance ** 2 / (2 * sigma ** 2))
        counts = background[i].sum(0)
        weighted_counts = (frame_weights * background[i]).sum(0)
        block_bg = counts.reshape(block_shape).sum((1, 3))
        weights.append(((frame_weights * eligible[i, :, None, None]).sum(0)
                        / max(int(eligible[i].sum()), 1)).astype(np.float32))
        block_counts.append(block_bg)
        block_weights.append((weighted_counts.reshape(block_shape).sum((1, 3))
                              / np.maximum(block_bg, 1)).astype(np.float32))
    result = {"valid": valid.numpy(), "present": present.numpy(), "hand_present": hand_present.numpy(),
              "centers_in_frame": centers_in_frame, "rectangle": rectangle,
              "weights": np.stack(weights), "block_counts": np.stack(block_counts),
              "block_weights": np.stack(block_weights), "parameters": parameters}
    rectangle_drop = rectangle & ~body_np
    for rows, cols in sorted(set(tuple(map(int, size)) for size in spatial_sizes)):
        result.update(_footprint_geometry(body_np, rectangle_drop, background, valid.numpy(), rows, cols, block_size))
    return result


def _random_draws(batch, block_rows, block_cols, alpha, beta, seed):
    def draw():
        # Public distribution API samples on CPU; branches have independent draws.
        fractions = torch.distributions.Beta(torch.full((batch, 2), float(alpha), device="cpu"),
                                             torch.full((batch, 2), float(beta), device="cpu")).sample()
        return fractions, torch.rand(batch, 2, block_rows, block_cols, device="cpu")
    if seed is None:
        return draw()
    # Beta.sample has no generator argument. An isolated CPU fork gives the
    # supplied generator's sequence without touching CUDA or caller RNG state.
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    with torch.random.fork_rng(devices=[]):
        torch.random.set_rng_state(generator.get_state())
        return draw()


def _pixel_count(mask):
    """Count CPU bool pixels without materializing an int64 image.

    ``Tensor.sum`` promotes a bool mask to int64. For B16 x T9 x 256 x 320
    this transient is about 90 MiB per diagnostic reduction, on the training
    process's critical path. NumPy counts the same pixels directly; keep the
    scalar int64/float32 arithmetic below unchanged.
    """
    return torch.tensor(np.count_nonzero(mask.numpy()), dtype=torch.int64, device="cpu")


def sample_dual_pixel_masks(body, hand, centers, center_valid, *, active=None,
                            image_is_pad=None, seed=None, geometry=None,
                            rectangle_fraction=.3, beta_alpha=6., beta_beta=14.,
                            sigma=38.4, floor=.2, block_size=16):
    """Draw independent branch Beta budgets and clip-fixed weighted blocks.

    Motion drops rectangle/background only, never body pixels. Camera also
    drops the body. Random budgets exclude both body and rectangle pixels.
    Padding and missing-body frames are never erased or counted in a budget.
    """
    body, hand, centers, center_valid, valid = _inputs(body, hand, centers, center_valid, image_is_pad)
    b, t, h, w = body.shape
    parameters = _parameters(h, w, rectangle_fraction, sigma, floor, block_size)
    if not math.isfinite(beta_alpha) or not math.isfinite(beta_beta) or min(beta_alpha, beta_beta) <= 0:
        raise ValueError("Beta parameters must be finite and positive")
    if geometry is None:
        geometry = prepare_dual_mask_geometry(body, hand, centers, center_valid,
            image_is_pad=~valid, rectangle_fraction=rectangle_fraction, sigma=sigma,
            floor=floor, block_size=block_size)
    elif image_is_pad is None:
        valid = torch.as_tensor(geometry["valid"]).bool()
    if not np.array_equal(geometry["parameters"], parameters):
        raise ValueError("Precomputed dual featuremask geometry parameters changed")
    if tuple(geometry["rectangle"].shape) != (b, t, h, w):
        raise ValueError("Precomputed dual featuremask geometry shape changed")
    if valid.shape != (b, t) or not np.array_equal(geometry["valid"], valid.numpy()):
        raise ValueError("Precomputed dual featuremask padding changed")
    active = torch.ones(b, dtype=torch.bool, device="cpu") if active is None else torch.as_tensor(active).detach().cpu().bool()
    if active.shape != (b,):
        raise ValueError("active must contain one boolean per clip")
    present, hand_present = body.flatten(2).any(-1), hand.flatten(2).any(-1)
    eligible = (present & valid)[:, :, None, None]
    rectangle = torch.as_tensor(geometry["rectangle"]).bool()
    background = (~body) & ~rectangle & eligible
    enabled = active[:, None, None, None]
    rectangle_drop = rectangle & ~body & enabled
    background_count = _pixel_count(background).clamp_min(1)
    nonbody_count = _pixel_count((~body) & eligible).clamp_min(1)
    eligible_pixel_count = (eligible.sum() * h * w).clamp_min(1)
    fractions, uniforms = _random_draws(b, h // block_size, w // block_size,
                                        beta_alpha, beta_beta, seed)
    valid_count = valid.sum().clamp_min(1)
    stats = {"enabled_fraction": active.float().mean(),
             "missing_body_fraction": ((~present) & valid).sum().float() / valid_count,
             "missing_hand_fraction": ((~hand_present) & valid).sum().float() / valid_count,
             "missing_center_fraction": ((~torch.as_tensor(geometry["centers_in_frame"]).any(-1))
                                          & valid).sum().float() / valid_count}
    result = {"stats": stats, "active": active}
    for branch_index, branch in enumerate(("motion", "camera")):
        patterns = []
        for i in range(b):
            counts = np.asarray(geometry["block_counts"][i])
            weights = np.asarray(geometry["block_weights"][i])
            scores = -np.log1p(-uniforms[i, branch_index].numpy()) / np.maximum(weights, 1e-12)
            available = np.flatnonzero(counts.ravel() > 0)
            order = available[np.argsort(scores.ravel()[available], kind="stable")]
            totals = np.concatenate(([0], np.cumsum(counts.ravel()[order])))
            count = int(np.argmin(np.abs(totals - float(fractions[i, branch_index]) * counts.sum()))) if active[i] else 0
            chosen = np.zeros(counts.size, bool)
            chosen[order[:count]] = True
            patterns.append(chosen.reshape(counts.shape))
        block_pattern = torch.from_numpy(np.stack(patterns))
        pattern = block_pattern.repeat_interleave(block_size, 1).repeat_interleave(block_size, 2)
        random_drop = pattern[:, None] & background
        pixel_drop = rectangle_drop | random_drop
        if branch == "camera":
            pixel_drop = pixel_drop | (body & eligible & enabled)
        branch_stats = {
            "random_target_fraction": fractions[:, branch_index].mean(),
            "random_fraction": _pixel_count(random_drop).float() / background_count,
            "background_fraction": _pixel_count(pixel_drop & ~body).float() / nonbody_count,
            "pixel_fraction": _pixel_count(pixel_drop).float() / eligible_pixel_count,
        }
        result[branch] = {"body": body, "pixel_drop": pixel_drop, "rectangle_drop": rectangle_drop,
                          "random_drop": random_drop, "rectangle": rectangle,
                          "weights": torch.as_tensor(geometry["weights"]), "geometry": geometry,
                          "pattern": pattern, "block_pattern": block_pattern,
                          "valid": valid, "present": present, "active": active,
                          "fractions": fractions[:, branch_index], "stats": branch_stats}
        stats.update({f"{branch}/{key}": value for key, value in branch_stats.items()})
    return result


def _mapped_masks(diagnostics, groups, rows, cols, *, branches=("motion", "camera")):
    motion = diagnostics["motion"]
    body, valid, present = (motion[key] for key in ("body", "valid", "present"))
    b, _, _, _ = body.shape
    geometry = motion["geometry"]
    suffix = f"{rows}_{cols}"
    if f"area_{suffix}" not in geometry:
        # Unconfigured grids remain correct without an EDT or feature encode.
        rectangle = motion["rectangle"]
        eligible = (valid & present)[:, :, None, None]
        geometry = _footprint_geometry(body.numpy(), (rectangle & ~body).numpy(),
            ((~body) & ~rectangle & eligible).numpy(), valid.numpy(), rows, cols,
            int(motion["geometry"]["parameters"][-1]))
    body_overlap = torch.as_tensor(geometry[f"body_overlap_{suffix}"]).bool()
    rectangle_counts = np.asarray(geometry[f"rectangle_counts_{suffix}"])
    background_counts = np.asarray(geometry[f"background_counts_{suffix}"])
    block_indices = np.asarray(geometry[f"block_indices_{suffix}"])
    areas = torch.as_tensor(geometry[f"area_{suffix}"]).long()
    if body_overlap.shape != (*body.shape[:2], rows, cols):
        raise ValueError("Precomputed dual token footprint shape changed")
    result = {}
    for branch in branches:
        diag = diagnostics[branch]
        patterns = diag["block_pattern"].numpy().reshape(b, -1)
        chosen = patterns[np.arange(b)[:, None, None, None], block_indices]
        counts = rectangle_counts + (background_counts * chosen[:, None]).sum(-1, dtype=np.int64)
        counts = torch.from_numpy(counts)
        masks = []
        for indices in groups:
            available = valid[:, indices]
            count = available.sum(1)
            covered = (counts[:, indices] * available[:, :, None, None]).sum(1)
            half_covered = 2 * covered >= count[:, None, None] * areas
            touches_body = body_overlap[:, indices].any(1)
            mask = (half_covered & ~touches_body) if branch == "motion" else (half_covered | touches_body)
            safe = (count > 0) & ~(available & ~present[:, indices]).any(1) & diag["active"]
            masks.append(mask & safe[:, None, None])
        result[branch] = torch.stack(masks, 1)
    return result


def mask_dual_feature_sources(features, diagnostics, *, motion_only=False):
    """Return (motion, camera) feature dictionaries, preserving source tensors.

    Wan masks act on native [B,C,T,H,W] values before Q-Former patchification.
    DINO and V-JEPA reuse the existing validated temporal alignment groups.
    Motion-only consumers return ``(motion, None)``: retain the exact CPU
    pixel-mask draws/diagnostics, but never map or allocate camera features.
    """
    body = diagnostics["motion"]["body"]
    b, frames, height, width = body.shape
    if "wan2_2_vae" not in features or features["wan2_2_vae"].ndim != 5:
        raise ValueError("Expected raw Wan [B,C,T,H,W] features for temporal mapping")
    vae_frames = features["wan2_2_vae"].shape[2]
    branches = ("motion",) if motion_only else ("motion", "camera")
    output = {branch: {} for branch in branches}
    masks_by_grid = {}
    for branch in output:
        diagnostics[branch]["token_masks"] = {}
    for name, feature in features.items():
        groups = temporal_groups(frames, vae_frames, name)
        if feature.shape[0] != b:
            raise ValueError("Mask/VFM batch size mismatch")
        if name == "wan2_2_vae":
            rows, cols = feature.shape[-2:]
            if feature.shape[2] != len(groups):
                raise ValueError("Wan feature time mismatch")
        else:
            if feature.ndim not in (3, 4):
                raise ValueError(f"Unexpected {name} feature shape {feature.shape}")
            count = math.prod(feature.shape[1:-1])
            if name == "dino_video":
                rows = cols = math.isqrt(count // len(groups))
            else:
                rows, cols = height // 16, width // 16
            if count != len(groups) * rows * cols:
                raise ValueError(f"Unexpected {name} grid: {feature.shape}, expected T={len(groups)}, H={rows}, W={cols}")
        key = (tuple(tuple(ids) for ids in groups), rows, cols)
        if key not in masks_by_grid:
            masks_by_grid[key] = _mapped_masks(diagnostics, groups, rows, cols, branches=branches)
        for branch in output:
            mask = masks_by_grid[key][branch]
            broadcast = mask[:, None] if name == "wan2_2_vae" else mask.reshape(*feature.shape[:-1], 1)
            output[branch][name] = feature.masked_fill(broadcast.to(feature.device), 0)
            diagnostics[branch]["token_masks"][name] = mask
            fraction = mask.float().mean()
            diagnostics[branch]["stats"][f"tokens/{name}"] = fraction
            diagnostics["stats"][f"{branch}/tokens/{name}"] = fraction
    return output["motion"], output.get("camera")
