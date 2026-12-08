"""Portable weights-only checkpoint interchange for MoBridge (Stage 1 & Stage 2).

Stage 1 (13-frame 320x256) and Stage 2 (61-frame 832x480) share identical
trainable architecture and tensor shapes, enabling direct Stage 1 -> Stage 2
weight initialization while rejecting incompatible architectures.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

FORMAT = "mobridge_weights_v1"
LEGACY_FORMATS = ("mobridge_61x480_weights_v1",)
MODEL = "SharedTCPManoFMStage1Model"
STAGE1 = "stage1_13x256"
STAGE2 = "stage2_61x480"
COMPONENTS = ("mot", "compressor", "proprio_encoder", "action_normalizer", "world_latent_normalizer")


def _fields(mapping, keys):
    return {key: mapping[key] for key in keys if key in mapping}


def stage_name(cfg) -> str:
    """Identify Stage 1 (13f 256p) vs Stage 2 (61f 480p) from model config."""
    cfg = asdict(cfg) if is_dataclass(cfg) else cfg
    stage = cfg.get("disentangled_stage1") or {}
    seq = stage.get("long_sequence") or {}
    horizon = int(cfg["action_horizon"])
    if not seq.get("enabled", False) and horizon == 12:
        return STAGE1
    if (
        bool(seq.get("enabled", False))
        and seq.get("protocol") == "chunk13_joint61_v1"
        and seq.get("highres_spatial_protocol") == "dualview_832x480_v1"
        and int(seq.get("num_encoder_chunks", 0)) == 5
        and horizon == 60
    ):
        return STAGE2
    raise ValueError(
        "Expected MoBridge Stage 1 (13-frame 320x256, horizon=12) "
        "or Stage 2 (61-frame 832x480, horizon=60) model configuration."
    )


def model_contract(cfg) -> dict:
    """Stage-invariant architecture contract shared by Stage 1 and Stage 2."""
    cfg = asdict(cfg) if is_dataclass(cfg) else cfg
    stage_name(cfg)  # Validate either Stage 1 or Stage 2
    stage = cfg["disentangled_stage1"]
    if (int(cfg["action_dim"]), int(cfg["proprio_dim"])) != (80, 102):
        raise ValueError("Expected MoBridge 80-D action / 102-D proprio interface.")
    body = _fields(
        cfg,
        (
            "action_dim",
            "proprio_dim",
            "world_latent_dim",
            "video_sample_stride",
            "vae_temporal_downsample_factor",
            "action_space_ids",
            "routed_action_io",
            "use_embodiment_context",
            "embodiment_source_ids",
            "num_embodiment_embeddings",
            "flow_train_shift",
            "flow_num_train_timesteps",
            "vae_patch_size",
            "compressor_num_layers",
            "compressor_num_heads",
            "compressor_ffn_dim",
            "hidden_dim",
        ),
    )
    body.update(
        _fields(
            stage,
            (
                "format_version",
                "motion_tokens",
                "camera_tokens",
                "sink_tokens",
                "physical_time",
                "source_action_space_ids",
                "wan_native_preservation",
                "action_representation",
                "camera_representation",
                "video_latent_cross_attention",
            ),
        )
    )
    body["hand"] = _fields(
        stage["shared_tcp_mano_fm"],
        ("protocol", "tcp_frame_protocol", "tcp_label_protocol", "sequence_timestep_precision"),
    )
    body["lora"] = cfg["video_lora"]
    expert_cfg = cfg["fastwam_initialization"]
    body["experts"] = {
        name: {
            k: v
            for k, v in expert_cfg[name].items()
            if k not in ("use_gradient_checkpointing", "gradient_checkpointing_offload")
        }
        for name in ("video_dit_config", "action_dit_config", "latent_dit_config")
    }
    vfms = cfg["vfms"]
    body["vfm_order"] = list(vfms["enabled"])
    body["vfms"] = {
        name: _fields(
            vfms[name],
            (
                "attention_mode",
                "input_size",
                "n_blocks",
                "feature_dim",
                "effective_fps",
                "use_warmup_frame",
                "normalize_features",
                "checkpoint_key",
                "image_size",
                "num_frames",
                "patch_size",
                "tubelet_size",
            ),
        )
        for name in vfms["enabled"]
    }
    identity = (cfg.get("wan21_i2v") or {}).get("asset_identity")
    if identity is not None:
        body["base"] = {
            "config": identity["config"],
            "files": {
                Path(f["path"]).name: _fields(f, ("size", "header_sha256"))
                for f in identity["files"]
            },
        }
    return body


def _normalize_legacy_contract(contract: dict) -> dict:
    """Strip stage-specific keys from legacy 61x480 contracts for unified comparison."""
    cleaned = dict(contract)
    cleaned.pop("action_horizon", None)
    cleaned.pop("latent_sequence", None)
    if isinstance(cleaned.get("hand"), Mapping):
        cleaned["hand"] = {k: v for k, v in cleaned["hand"].items() if k != "temporal_sampling"}
    return cleaned


def build_checkpoint_payload(model, *, step: int) -> dict:
    """Serialize portable MoBridge model components on CPU."""
    contract = model_contract(model.cfg)
    stage = stage_name(model.cfg)
    payload = {
        "format": FORMAT,
        "class": MODEL,
        "stage": stage,
        "contract": contract,
        "step": int(step),
    }
    for name in COMPONENTS:
        module = getattr(model, name)
        payload[name] = {k: v.detach().cpu() for k, v in module.state_dict().items()}
    return payload


def weights_payload(path: str | Path) -> dict:
    """Read and normalize a MoBridge weights checkpoint (portable or legacy export)."""
    data = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if not isinstance(data, dict) or data.get("class") != MODEL:
        raise ValueError(f"Expected {MODEL} component weights.")
    fmt = data.get("format")
    if fmt == FORMAT:
        contract = data["contract"]
        stage = data.get("stage", STAGE2)
    elif fmt == "mobridge_61x480_weights_v1":
        contract = _normalize_legacy_contract(data["contract"])
        stage = STAGE2
    else:
        raise ValueError(
            "Unrecognized checkpoint format; supply a MoBridge weights file (not a DeepSpeed state directory)."
        )
    if any(
        not isinstance(data.get(name), Mapping)
        or not data[name]
        or not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in data[name].items())
        for name in COMPONENTS
    ):
        raise ValueError("Missing or malformed checkpoint component.")
    return {
        "format": FORMAT,
        "class": MODEL,
        "stage": stage,
        "contract": contract,
        **({"step": int(data["step"])} if data.get("step") is not None else {}),
        **{name: data[name] for name in COMPONENTS},
    }


def load_weights(model, path: str | Path, *, require_stage: str | None = None) -> int | None:
    """Load learned weights strictly; allows Stage 1 -> Stage 2 warm start when require_stage is None."""
    data = weights_payload(path)
    if require_stage is not None and data["stage"] != require_stage:
        raise ValueError(f"Expected a {require_stage} checkpoint, got {data['stage']}.")
    expected = model_contract(model.cfg)
    if type(model).__name__ != MODEL or data["contract"] != expected:
        keys = sorted(
            k for k in set(data["contract"]) | set(expected) if expected.get(k) != data["contract"].get(k)
        )
        raise ValueError(f"Checkpoint and requested model architecture differ: {keys}")
    modules = {k: getattr(model, k) for k in COMPONENTS}
    for name, module in modules.items():
        state = module.state_dict()
        incoming = data[name]
        if set(state) != set(incoming) or any(state[k].shape != incoming[k].shape for k in state):
            raise ValueError(f"Checkpoint keys/shapes differ in {name}; refusing partial initialization.")
    for name, module in modules.items():
        module.load_state_dict(data[name], strict=True)
    return data.get("step")


def main():
    parser = argparse.ArgumentParser(description="Inspect or export portable MoBridge weights.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, help="Write a clean portable weights file; omit to inspect only.")
    args = parser.parse_args()
    data = weights_payload(args.checkpoint)
    print(
        f"{data['class']} ({data['stage']})"
        + (f", step {data['step']}" if "step" in data else "") + "; "
        + ", ".join(f"{k}: {len(data[k])} tensors" for k in COMPONENTS)
    )
    if args.output is None:
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        parser.error("--output exists; choose a new destination")
    with NamedTemporaryFile(prefix="weights-", suffix=".pt", dir=args.output.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        torch.save(data, temporary)
        os.link(temporary, args.output)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
