"""Cheap, explicit identities for native Wan2.1-I2V local assets.

These identities hash config/safetensors *headers* and file stat metadata. They
do not hash the tensor bodies and cannot detect a file replaced with identical
size/mtime/header. No Torch, GPU or tensor payload loading occurs here.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import math
from pathlib import Path
import struct


IDENTITY_PROTOCOL = "wan21_i2v_stat_config_headers_v1"


def _plain(value):
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_plain(v) for v in value]
    return value


def identity_digest(value):
    return hashlib.sha256(json.dumps(_plain(value), sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def file_identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    if not path.is_file() or stat.st_size == 0:
        raise ValueError(f"Missing/empty required file: {path}")
    return dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def safetensors_header(path):
    path = Path(path)
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Truncated safetensors header: {path}")
        size = struct.unpack("<Q", prefix)[0]
        if not 0 < size <= min(path.stat().st_size - 8, 64 * 1024 * 1024):
            raise ValueError(f"Invalid safetensors header length: {path}: {size}")
        return json.loads(stream.read(size))


def inspect_wan21_assets(directory):
    """Inspect native I2V-14B config, shard headers, codec/CLIP/T5 file stats."""
    directory = Path(directory).resolve()
    config = json.loads((directory / "config.json").read_text())
    expected = dict(model_type="i2v", dim=5120, ffn_dim=13824, in_dim=36,
                    out_dim=16, num_heads=40, num_layers=40)
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Expected native Wan2.1-I2V-14B config, got {config}")
    index = json.loads((directory / "diffusion_pytorch_model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    tensors, files = {}, []
    for name in sorted(set(weight_map.values())):
        path = (directory / name).resolve()
        if not path.is_relative_to(directory):
            raise ValueError(f"Out-of-directory weight shard: {name}")
        header = safetensors_header(path)
        for key, value in header.items():
            if key == "__metadata__":
                continue
            if key in tensors or weight_map.get(key) != name:
                raise ValueError(f"Duplicate/unindexed tensor: {key}")
            tensors[key] = value
        files.append(dict(file_identity(path), header_sha256=identity_digest(header)))
    if set(weight_map) != set(tensors):
        raise ValueError("Weight index and shard headers disagree")
    if tensors.get("patch_embedding.weight", {}).get("shape") != [5120, 36, 1, 2, 2]:
        raise ValueError("I2V patch embedding must have native 36-channel input")
    if not all(f"blocks.{layer}.cross_attn.k_img.weight" in tensors for layer in range(40)):
        raise ValueError("Missing native image cross-attention weights")
    for name in ("Wan2.1_VAE.pth", "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
                 "models_t5_umt5-xxl-enc-bf16.pth"):
        files.append(file_identity(directory / name))
    for name in ("google/umt5-xxl", "xlm-roberta-large"):
        if not (directory / name).is_dir():
            raise FileNotFoundError(f"Missing tokenizer directory: {directory / name}")
    params = sum(math.prod(value["shape"]) for value in tensors.values())
    identity = dict(protocol=IDENTITY_PROTOCOL, directory=str(directory), config=config, files=files)
    return dict(directory=str(directory), tensor_count=len(tensors), parameters=params,
                bf16_backbone_gib=params * 2 / 1024**3,
                fingerprint=identity_digest(identity), identity=identity, config=config, files=files,
                inspection="stat/config/header identity only; not a tensor-body checksum or GPU validation")


def bind_wan21_asset_identity(options, *, require_bound=False):
    """Return config options bound to current assets, rejecting identity drift.

    Call when constructing the new task before loading large weights. For a
    saved native-I2V checkpoint pass ``require_bound=True`` to reject absent
    provenance. The caller is responsible for persisting the returned options
    as ``cfg.wan21_i2v``. Existing mappings are never mutated.
    """
    result = _plain(dict(options))
    saved_identity = result.get("asset_identity")
    saved_fingerprint = result.get("asset_fingerprint")
    if require_bound and (saved_identity is None or saved_fingerprint is None):
        raise ValueError("Native I2V checkpoint is missing its bound Wan2.1 asset identity")
    if saved_identity is not None:
        if saved_identity.get("protocol") != IDENTITY_PROTOCOL:
            raise ValueError("Unknown Wan2.1 asset identity protocol")
        if saved_fingerprint is None or identity_digest(saved_identity) != saved_fingerprint:
            raise ValueError("Recorded Wan2.1 asset identity/fingerprint disagree")
    current = inspect_wan21_assets(result["checkpoint_dir"])
    if saved_fingerprint is not None and saved_fingerprint != current["fingerprint"]:
        raise ValueError("Wan2.1 local assets changed (stat/config/header identity mismatch)")
    result["asset_identity"] = current["identity"]
    result["asset_fingerprint"] = current["fingerprint"]
    return result
