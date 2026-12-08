"""Deterministic initial noise for the 61-frame, 832x480, batch-one RGB transfer interface."""
from __future__ import annotations

import argparse
import ctypes
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import uuid

import numpy as np
import torch


# Draw order is part of the model's sampling contract; do not sort the keys.
SHAPES = {"video": (1, 16, 16, 60, 104), "action": (1, 60, 80), "camera": (1, 60, 9)}
OFFSETS = (8, 12, 16)
SEED42 = {
    "video": "158931ccdab06aea7c970d87f5c0ac556caec3a055e1b2aa7374e5bec727984a",
    "action": "7b2af68d28a06cf7e4505bf4268091a3d003b6bb8a28e0b597a0555b5dacafe7",
    "camera": "2f644668be990b1ac2bb0f60bfc5bbcf2ffa9e1891badd059082b8eb4a716949",
}


def digest(array):
    # Contiguous little-endian FP32 digest with dtype/shape header.
    return hashlib.sha256(f"torch.float32:{list(array.shape)}:".encode() + array.tobytes()).hexdigest()


def _compile_kernel(compiler: str, cu_path: Path, arch: str, target_so: Path) -> None:
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O3",
            f"-arch=sm_{arch}",
            "-shared",
            "-Xcompiler=-fPIC",
            str(cu_path),
            "-o",
            str(target_so),
        ],
        check=True,
    )


def _cached_so_path(cu_path: Path, arch: str) -> Path | None:
    cache_root = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")) / "mobridge"
    src_hash = hashlib.sha256(cu_path.read_bytes()).hexdigest()[:12]
    try:
        cache_root.mkdir(parents=True, exist_ok=True)
        return cache_root / f"philox_noise_sm{arch}_{src_hash}.so"
    except OSError:
        return None


@lru_cache(maxsize=None)
def _library(arch, supplied):
    if supplied:
        lib = ctypes.CDLL(str(Path(supplied).expanduser().resolve(strict=True)))
    else:
        cu_path = Path(__file__).with_name("philox_noise.cu")
        cached = _cached_so_path(cu_path, arch)
        if cached is not None and cached.is_file():
            lib = ctypes.CDLL(str(cached))
        else:
            root = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
            compiler = shutil.which("nvcc") or str(root / "bin/nvcc")
            if not Path(compiler).is_file():
                raise RuntimeError(
                    "Default deterministic GPU noise requires nvcc (CUDA_HOME) or MOBRIDGE_NOISE_LIB. "
                    "Use --noise-backend native for standard PyTorch GPU RNG."
                )
            if cached is not None:
                tmp_so = cached.with_name(f".{cached.name}.{uuid.uuid4().hex}.tmp")
                try:
                    _compile_kernel(compiler, cu_path, arch, tmp_so)
                    os.replace(tmp_so, cached)
                finally:
                    tmp_so.unlink(missing_ok=True)
                lib = ctypes.CDLL(str(cached))
            else:
                with tempfile.TemporaryDirectory(prefix="mobridge-noise-") as tmp:
                    so = Path(tmp) / "kernel.so"
                    _compile_kernel(compiler, cu_path, arch, so)
                    lib = ctypes.CDLL(str(so))  # Linux keeps the loaded image after unlink.
    lib.philox_normal_cpu_output.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.philox_normal_cpu_output.restype = ctypes.c_int
    lib.philox_cuda_error.argtypes = [ctypes.c_int]
    lib.philox_cuda_error.restype = ctypes.c_char_p
    return lib


def initial_noise(backend, seed, device):
    """No global RNG mutation. Camera/action states are drawn even for RGB-only output."""
    if not 0 <= seed < 2**64:
        raise ValueError("Use an unsigned 64-bit seed.")
    device = torch.device(device)
    if backend in ("native", "cpu"):
        rng_device = device if backend == "native" else torch.device("cpu")
        g = torch.Generator(device=rng_device).manual_seed(seed)
        return {k: torch.randn(s, generator=g, device=rng_device, dtype=torch.float32) for k, s in SHAPES.items()}
    if backend != "default" or device.type != "cuda":
        raise ValueError("Default deterministic noise backend requires a CUDA device.")
    with torch.cuda.device(device):
        cap = torch.cuda.get_device_capability(device)
        lib = _library(f"{cap[0]}{cap[1]}", os.environ.get("MOBRIDGE_NOISE_LIB"))
        result, offset = {}, 0
        for (name, shape), expected in zip(SHAPES.items(), OFFSETS):
            array, nxt = np.empty(shape, dtype="<f4"), ctypes.c_uint64()
            err = lib.philox_normal_cpu_output(
                array.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                array.size,
                seed,
                offset,
                ctypes.byref(nxt),
            )
            if err:
                raise RuntimeError(f"Noise kernel ({name}): {lib.philox_cuda_error(err).decode()}")
            offset = nxt.value
            if offset != expected or (seed == 42 and digest(array) != SEED42[name]):
                raise RuntimeError(f"Noise kernel ({name}): Philox offset or seed-42 digest mismatch")
            result[name] = torch.from_numpy(array)
        return result


if __name__ == "__main__":
    argparse.ArgumentParser(description="Verify default deterministic seed-42 noise digests.").parse_args()
    for (name, value), offset in zip(initial_noise("default", 42, "cuda").items(), OFFSETS):
        print(f"{name}: {digest(value.numpy())}  next_offset={offset}")
