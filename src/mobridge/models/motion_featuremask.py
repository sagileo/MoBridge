"""Post-VFM numerical masking. Alignment footprints are not receptive fields.

SAM3 caches provide guarded body masks. Only motion memory is modified; callers
must retain original features for camera, sink (legacy models), and video loss.
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn.functional as F


def prepare_mask_geometry(body, hand, *, image_is_pad=None, sigma=38.4, floor=.2,
                          block_size=16, spatial_sizes=()):
    """Deterministic CPU work suitable for DataLoader workers; consumes no RNG.

    Arrays intentionally remain NumPy through collation/Accelerate placement.
    Random block selection still happens in the training process, so worker
    prefetch and resume do not change the sequence of training random draws.
    """
    from scipy.ndimage import distance_transform_edt

    body = torch.as_tensor(body).detach().cpu().bool()
    hand = torch.as_tensor(hand).detach().cpu().bool()
    if body.ndim != 4 or body.shape != hand.shape:
        raise ValueError("Body/hand masks must have equal [B,T,H,W] shape")
    hand = hand & body
    b, t, h, w = body.shape
    if block_size <= 0 or h % block_size or w % block_size or sigma <= 0 or not 0 < floor <= 1:
        raise ValueError("Invalid featuremask geometry parameters")
    valid = (torch.ones(b, t, dtype=torch.bool) if image_is_pad is None
             else ~torch.as_tensor(image_is_pad).detach().cpu().bool())
    if valid.shape != (b, t):
        raise ValueError("image_is_pad must match mask time axis")
    present, hand_present = body.flatten(2).any(-1), hand.flatten(2).any(-1)
    background = (~body) & (valid & present)[:, :, None, None]
    weights, block_counts, block_weights = [], [], []
    for i in range(b):
        distance = np.stack([distance_transform_edt(~m.numpy()) if m.any()
                             else np.full((h, w), np.inf) for m in hand[i]])
        frame_weights = floor + (1 - floor) * np.exp(-distance ** 2 / (2 * sigma ** 2))
        eligible = (valid[i] & present[i]).numpy()
        counts = background[i].numpy().sum(0)
        mean_weight = (frame_weights * eligible[:, None, None]).sum(0) / max(int(eligible.sum()), 1)
        shape = (h // block_size, block_size, w // block_size, block_size)
        block_bg = counts.reshape(shape).sum((1, 3))
        weights.append(mean_weight.astype(np.float32))
        block_counts.append(block_bg)
        block_weights.append((mean_weight * counts).reshape(shape).sum((1, 3)) / np.maximum(block_bg, 1))
    result = {"valid": valid.numpy(), "present": present.numpy(), "hand_present": hand_present.numpy(),
              "weights": np.stack(weights), "block_counts": np.stack(block_counts),
              "block_weights": np.stack(block_weights),
              "parameters": np.asarray([sigma, floor, block_size], np.float64)}
    for rows, cols in set(tuple(map(int, size)) for size in spatial_sizes):
        protected = F.adaptive_max_pool2d(body.reshape(b * t, 1, h, w).float(), (rows, cols))
        protected = protected.reshape(b, t, rows, cols).bool()
        protected |= ((~present) & valid)[:, :, None, None]
        result[f"protected_{rows}_{cols}"] = protected.numpy()
    return result


def sample_pixel_masks(body, hand, *, active=None, image_is_pad=None, seed=None,
                       fraction=.3, sigma=38.4, floor=.2, block_size=16, geometry=None):
    """One weighted block draw per clip; padding/missing bodies never masked.

    Distance transforms are CPU geometry, not encoder calls. Random draws use
    torch's checkpointed CPU RNG, or an isolated generator for explicit eval.
    """
    from scipy.ndimage import distance_transform_edt

    body = torch.as_tensor(body).detach().to(device="cpu", dtype=torch.bool)
    hand = torch.as_tensor(hand).detach().to(device="cpu", dtype=torch.bool)
    if body.ndim != 4 or body.shape != hand.shape:
        raise ValueError("Body/hand masks must have equal [B,T,H,W] shape")
    b, t, h, w = body.shape
    if block_size <= 0 or h % block_size or w % block_size:
        raise ValueError("Mask dimensions must be divisible by block_size")
    if not 0 <= fraction < 1 or sigma <= 0 or not 0 < floor <= 1:
        raise ValueError("Invalid featuremask sampling parameters")
    if geometry is not None:
        if not np.array_equal(geometry["parameters"], [sigma, floor, block_size]):
            raise ValueError("Precomputed featuremask geometry parameters changed")
        if tuple(geometry["valid"].shape) != (b, t):
            raise ValueError("Precomputed featuremask geometry shape changed")
    hand = hand & body
    valid = (torch.ones(b, t, dtype=torch.bool) if geometry is None
             else torch.as_tensor(geometry["valid"]).clone().bool())
    if image_is_pad is not None and geometry is None:
        pad = torch.as_tensor(image_is_pad).detach().cpu().bool()
        if pad.shape != (b, t):
            raise ValueError("image_is_pad must match mask time axis")
        valid &= ~pad
    present = body.flatten(2).any(-1)
    hand_present = hand.flatten(2).any(-1)
    active = torch.ones(b, dtype=torch.bool) if active is None else torch.as_tensor(active).detach().cpu().bool()
    if active.shape != (b,):
        raise ValueError("active must contain one boolean per clip")
    generator = None if seed is None else torch.Generator().manual_seed(int(seed))
    uniforms = torch.rand((b, h // block_size, w // block_size), generator=generator).numpy()
    patterns, weights, drops = [], [], []
    for i in range(b):
        eligible = (valid[i] & present[i]).numpy()
        background = (~body[i]).numpy() & eligible[:, None, None]
        counts = background.sum(0)
        if geometry is not None:
            mean_weight = geometry["weights"][i]
            block_bg, block_weight = geometry["block_counts"][i], geometry["block_weights"][i]
        elif not active[i]:
            # Keep the same random draws, but do not run 33 EDTs for a sample
            # which cannot mask anything. Its diagnostic weight map is unused.
            mean_weight = np.zeros((h, w), np.float32)
            block_bg = counts.reshape(h // block_size, block_size, w // block_size, block_size).sum((1, 3))
            block_weight = np.ones_like(block_bg)
        else:
            distance = np.stack([distance_transform_edt(~m.numpy()) if m.any()
                                 else np.full((h, w), np.inf) for m in hand[i]])
            frame_weights = floor + (1 - floor) * np.exp(-distance ** 2 / (2 * sigma ** 2))
            # Missing anchors contribute a uniform floor, not a fabricated center.
            mean_weight = (frame_weights * eligible[:, None, None]).sum(0) / max(int(eligible.sum()), 1)
            shape = (h // block_size, block_size, w // block_size, block_size)
            block_bg = counts.reshape(shape).sum((1, 3))
            block_weight = (mean_weight * counts).reshape(shape).sum((1, 3)) / np.maximum(block_bg, 1)
        score = -np.log1p(-uniforms[i]) / np.maximum(block_weight, 1e-12)
        order = np.argsort(score.ravel(), kind="stable")
        totals = np.concatenate([[0], np.cumsum(block_bg.ravel()[order])])
        count = int(np.argmin(np.abs(totals - fraction * counts.sum()))) if active[i] else 0
        chosen = np.zeros(block_bg.size, bool)
        chosen[order[:count]] = True
        pattern = chosen.reshape(block_bg.shape).repeat(block_size, 0).repeat(block_size, 1)
        patterns.append(pattern)
        weights.append(mean_weight.astype(np.float32))
        drops.append(pattern[None] & background)
    drop = torch.from_numpy(np.stack(drops))
    denominator = ((~body) & (valid & present)[:, :, None, None]).sum().clamp_min(1)
    return {"body": body, "pixel_drop": drop, "weights": torch.from_numpy(np.stack(weights)), "geometry": geometry,
            "pattern": torch.from_numpy(np.stack(patterns)), "valid": valid, "active": active,
            "stats": {"enabled_fraction": active.float().mean(),
                      "background_fraction": drop.sum().float() / denominator,
                      "missing_body_fraction": ((~present) & valid).sum().float() / valid.sum().clamp_min(1),
                      "missing_hand_fraction": ((~hand_present) & valid).sum().float() / valid.sum().clamp_min(1)}}


def zero_top_left_features(features, frames, height, width):
    """Numerical motion-only ablation; grid-cell centers in the top-left quarter.

    Does not change RGB, shared feature tensors, camera memory, or attention.
    Grid coordinates describe spatial alignment, not full VFM receptive fields.
    """
    import math
    vae_frames = features['wan2_2_vae'].shape[2]
    result = {}
    for name, feature in features.items():
        groups = temporal_groups(frames, vae_frames, name)
        if name == 'wan2_2_vae':
            rows, cols = feature.shape[-2:]
            if feature.ndim != 5 or feature.shape[2] != len(groups):
                raise ValueError('Unexpected Wan feature layout')
        else:
            count = math.prod(feature.shape[1:-1])
            if name == 'dino_video':
                rows = cols = math.isqrt(count // len(groups))
            else:
                rows, cols = height // 16, width // 16
            if feature.ndim not in (3, 4) or count != len(groups) * rows * cols:
                raise ValueError(f'Unexpected {name} spatial/temporal layout')
        mask = torch.zeros((feature.shape[0], len(groups), rows, cols), dtype=torch.bool, device=feature.device)
        mask[:, :, :rows // 2, :cols // 2] = True
        broadcast = mask[:, None] if name == 'wan2_2_vae' else mask.reshape(*feature.shape[:-1], 1)
        result[name] = feature.masked_fill(broadcast, 0)
    return result


def temporal_groups(frames, vae_frames, source):
    if frames < 1 or vae_frames != (frames - 1) // 4 + 1 or (frames - 1) % 4:
        raise ValueError("Feature masking requires a 4k+1 RGB clip and matching Wan time axis")
    sampled = torch.linspace(0, frames - 1, vae_frames).round().long().tolist()
    if source == "wan2_2_vae":
        return [[0]] + [list(range(i - 3, i + 1)) for i in range(4, frames, 4)]
    if source == "dino_video":
        return [[i] for i in sampled]
    if source == "vjepa2_1":
        return [[sampled[i], sampled[min(i + 1, len(sampled) - 1)]] for i in range(0, len(sampled), 2)]
    raise ValueError(f"No validated featuremask mapping for {source}")


def mapped_token_mask(body, drop, valid, groups, height, width, *, pattern=None, geometry=None):
    b, t, h, w = body.shape
    key = f"protected_{height}_{width}"
    if pattern is not None and geometry is not None and key in geometry:
        protected = torch.as_tensor(geometry[key]).bool()
        if protected.shape != (b, t, height, width):
            raise ValueError("Precomputed token protection shape changed")
        # Unprotected cells contain no body pixels. Their coverage is therefore
        # exactly the fixed spatial pattern's coverage, independent of frame.
        # Missing-body frames are protected everywhere; padding is not counted.
        coverage = F.adaptive_avg_pool2d(pattern[:, None].float(), (height, width))[:, 0]
        return torch.stack([(coverage >= .5) & ~protected[:, ids].any(1)
                            & valid[:, ids].any(1)[:, None, None] for ids in groups], dim=1)
    protected = F.adaptive_max_pool2d(body.reshape(b * t, 1, h, w).float(), (height, width)).reshape(b, t, height, width).bool()
    # A missed body is unknown, not proven background. Do not erase a temporal
    # token merely because its other frame(s) happen to reach 50% coverage.
    protected |= ((~body.flatten(2).any(-1)) & valid)[:, :, None, None]
    coverage = F.adaptive_avg_pool2d(drop.reshape(b * t, 1, h, w).float(), (height, width)).reshape(b, t, height, width)
    output = []
    for indices in groups:
        available = valid[:, indices, None, None]
        count = available.sum(1)
        covered = (coverage[:, indices] * available).sum(1) / count.clamp_min(1)
        output.append((covered >= .5) & ~protected[:, indices].any(1) & (count > 0))
    return torch.stack(output, dim=1)


def mask_feature_sources(features, diagnostics):
    """Return new tensors; never mutate native Wan decoder targets or memories."""
    body, drop, valid = (diagnostics[k] for k in ("body", "pixel_drop", "valid"))
    b, frames, height, width = body.shape
    if "wan2_2_vae" not in features or features["wan2_2_vae"].ndim != 5:
        raise ValueError("Expected raw Wan [B,C,T,H,W] features for temporal mapping")
    vae_frames = features["wan2_2_vae"].shape[2]
    masked, masks = {}, {}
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
        mask = mapped_token_mask(body, drop, valid, groups, rows, cols,
                                 pattern=diagnostics.get("pattern"), geometry=diagnostics.get("geometry"))
        masks[name] = mask
        broadcast = mask[:, None] if name == "wan2_2_vae" else mask.reshape(*feature.shape[:-1], 1)
        masked[name] = feature.masked_fill(broadcast.to(feature.device), 0)
        diagnostics["stats"][f"tokens/{name}"] = mask.float().mean()
    diagnostics["token_masks"] = masks
    return masked
