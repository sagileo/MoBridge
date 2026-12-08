from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


def ensure_fastwam_src(fastwam_src: str | Path | None = None) -> None:
    """Compatibility shim for configs created before the local runtime migration."""
    if fastwam_src is not None:
        warnings.warn(
            "fastwam_src is deprecated and ignored; Wan components are provided by mobridge.models.wan22.",
            DeprecationWarning,
            stacklevel=2,
        )


def _interpolate_last_dim(tensor: torch.Tensor, new_size: int) -> torch.Tensor:
    if tensor.shape[-1] == new_size:
        return tensor
    flat = tensor.reshape(-1, 1, tensor.shape[-1]).float()
    flat = F.interpolate(flat, size=new_size, mode="linear", align_corners=True)
    return flat.reshape(*tensor.shape[:-1], new_size)


def resize_tensor_to_shape(src: torch.Tensor, target_shape: tuple[int, ...]) -> torch.Tensor:
    if tuple(src.shape) == tuple(target_shape):
        return src
    out = src.float()
    while out.ndim < len(target_shape):
        out = out.unsqueeze(0)
    while out.ndim > len(target_shape):
        if out.shape[0] != 1:
            raise ValueError(f"Cannot reduce tensor rank: src={tuple(src.shape)} target={target_shape}")
        out = out.squeeze(0)
    for dim, new_size in enumerate(target_shape):
        if out.shape[dim] == new_size:
            continue
        perm = [i for i in range(out.ndim) if i != dim] + [dim]
        inv = [0] * out.ndim
        for i, p in enumerate(perm):
            inv[p] = i
        out_perm = out.permute(*perm).contiguous()
        prefix = out_perm.shape[:-1]
        out_perm = _interpolate_last_dim(out_perm, new_size).reshape(*prefix, new_size)
        out = out_perm.permute(*inv).contiguous()
    if tuple(out.shape) != target_shape:
        raise ValueError(f"Resize produced {tuple(out.shape)}, expected {target_shape}")
    return out.to(dtype=src.dtype)


def build_interpolated_actiondit_payload(
    *,
    video_expert,
    target_config: dict[str, Any],
    fastwam_src: str | Path | None = None,
    apply_alpha_scaling: bool = True,
) -> dict[str, Any]:
    """Build FastWAM ActionDiT-compatible payload from a Wan video expert.

    This is the same policy as FastWAM's `preprocess_action_dit_backbone.py`,
    generalized for both action DiT and latent DiT.
    """

    ensure_fastwam_src(fastwam_src)
    from mobridge.models.wan22.action_dit import ActionDiT

    target_config = dict(target_config)
    target = ActionDiT(**target_config)
    target_state = target.state_dict()
    source_state = video_expert.state_dict()
    backbone_keys = ActionDiT.backbone_key_set(target_state.keys())
    discarded_source_keys = []
    if getattr(video_expert, "has_image_input", False):
        if len(video_expert.blocks) != int(target_config["num_layers"]):
            raise ValueError("Native I2V latent conversion requires identical source/target layer counts")
        if (video_expert.num_heads, video_expert.attn_head_dim) != (
            int(target_config["num_heads"]), int(target_config["attn_head_dim"])
        ):
            raise ValueError("Native I2V latent conversion requires identical attention heads/head_dim")
        for key in sorted(set(source_state) - backbone_keys):
            known_video_only = key.startswith(("patch_embedding.", "head.", "img_emb."))
            known_image_attention = key.startswith("blocks.") and any(
                marker in key for marker in (".cross_attn.k_img.", ".cross_attn.v_img.", ".cross_attn.norm_k_img.")
            )
            if not (known_video_only or known_image_attention):
                raise ValueError(f"Unrecognized I2V source-only parameter during latent conversion: {key}")
            discarded_source_keys.append(key)

    payload_state: dict[str, torch.Tensor] = {}
    copied = 0
    interpolated = 0
    for key in sorted(backbone_keys):
        if key not in source_state:
            raise ValueError(f"Key `{key}` not found in Wan video DiT state dict")
        src = source_state[key].detach().cpu()
        dst = target_state[key].detach().cpu()
        if tuple(src.shape) == tuple(dst.shape):
            value = src
            copied += 1
        else:
            value = resize_tensor_to_shape(src, tuple(dst.shape))
            if apply_alpha_scaling and src.ndim >= 2 and src.shape[-1] != dst.shape[-1]:
                value = value.float() * ((float(src.shape[-1]) / float(dst.shape[-1])) ** 0.5)
            interpolated += 1
        payload_state[key] = value.to(dtype=dst.dtype).contiguous()

    return {
        "policy": {
            "source": "wan_video_dit",
            "target": "fastwam_action_dit_compatible",
            "skip_prefixes": list(ActionDiT.ACTION_BACKBONE_SKIP_PREFIXES),
            "alpha_scaling": bool(apply_alpha_scaling),
            "interpolation": "sequential_1d_linear_align_corners_true",
            "copied": copied,
            "interpolated": interpolated,
            "discarded_source_keys": discarded_source_keys,
        },
        "backbone_state_dict": payload_state,
        "meta": {
            "hidden_dim": int(target_config["hidden_dim"]),
            "ffn_dim": int(target_config["ffn_dim"]),
            "num_layers": int(target_config["num_layers"]),
            "num_heads": int(target_config["num_heads"]),
            "attn_head_dim": int(target_config["attn_head_dim"]),
            "text_dim": int(target_config["text_dim"]),
            "freq_dim": int(target_config["freq_dim"]),
            "eps": float(target_config["eps"]),
        },
    }


def load_wan22_video_expert(
    *,
    video_dit_config: dict[str, Any],
    fastwam_src: str | Path | None = None,
    device: str = "cuda",
    torch_dtype: torch.dtype = torch.bfloat16,
    model_id: str = "Wan-AI/Wan2.2-TI2V-5B",
    tokenizer_model_id: str = "Wan-AI/Wan2.1-T2V-1.3B",
    redirect_common_files: bool = True,
    skip_dit_load_from_pretrain: bool = False,
):
    ensure_fastwam_src(fastwam_src)
    from mobridge.models.wan22.helpers.loader import load_wan22_ti2v_5b_components

    components = load_wan22_ti2v_5b_components(
        device=device,
        torch_dtype=torch_dtype,
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        redirect_common_files=redirect_common_files,
        dit_config=video_dit_config,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        load_text_encoder=False,
        load_video_dit=True,
        load_vae=False,
    )
    if components.dit is None:
        raise RuntimeError("Wan2.2 video DiT was not loaded")
    return components.dit


def default_fastwam_dit_configs(
    action_dim: int,
    world_latent_dim: int = 32,
    *,
    action_hidden_dim: int = 1024,
    action_ffn_dim: int = 4096,
    latent_hidden_dim: int | None = None,
    latent_ffn_dim: int | None = None,
) -> dict[str, dict[str, Any]]:
    latent_hidden_dim = int(action_hidden_dim if latent_hidden_dim is None else latent_hidden_dim)
    latent_ffn_dim = int(latent_hidden_dim * 4 if latent_ffn_dim is None else latent_ffn_dim)
    video = {
        "has_image_input": False,
        "patch_size": [1, 2, 2],
        "in_dim": 48,
        "hidden_dim": 3072,
        "ffn_dim": 14336,
        "freq_dim": 256,
        "text_dim": 4096,
        "out_dim": 48,
        "num_heads": 24,
        "attn_head_dim": 128,
        "num_layers": 30,
        "eps": 1.0e-6,
        "seperated_timestep": True,
        "require_clip_embedding": False,
        "require_vae_embedding": False,
        "fuse_vae_embedding_in_latents": True,
        "use_gradient_checkpointing": True,
        "video_attention_mask_mode": "first_frame_causal",
        "action_conditioned": False,
        "action_dim": int(action_dim),
        "action_group_causal_mask_mode": "group_diagonal",
    }
    shared = {
        "num_heads": 24,
        "attn_head_dim": 128,
        "num_layers": 30,
        "text_dim": 4096,
        "freq_dim": 256,
        "eps": 1.0e-6,
        "use_gradient_checkpointing": True,
    }
    action = {
        **shared,
        "action_dim": int(action_dim),
        "hidden_dim": int(action_hidden_dim),
        "ffn_dim": int(action_ffn_dim),
    }
    latent = {
        **shared,
        "action_dim": int(world_latent_dim),
        "hidden_dim": int(latent_hidden_dim),
        "ffn_dim": int(latent_ffn_dim),
    }
    return {"video_dit_config": video, "action_dit_config": action, "latent_dit_config": latent}
