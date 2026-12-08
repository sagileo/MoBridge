"""Two RGB views of a single native timestamp decode, for the 61-frame MoT.

The source view and its prepared masks stay on the original 320x256 grid.
Only the generation view changes geometry. No cached labels/indices change.
"""
from __future__ import annotations

import hashlib
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


DECODER_HW = (480, 832)
ENCODER_HW = (256, 320)
PROTOCOL = "dualview_832x480_v1"
_CAPTURE = ContextVar("mobridge_native_rgb_capture", default=None)
_EVAL_MODE = ContextVar("mobridge_decoder_eval_mode", default="resize")


def _mode(mode):
    if mode not in ("resize", "center_crop"):
        raise ValueError(f"Unknown generation RGB spatial mode: {mode!r}")
    return mode


@contextmanager
def decoder_eval_mode(mode):
    """Choose a deterministic target crop in the process fetching a val sample."""
    token = _EVAL_MODE.set(_mode(mode))
    try:
        yield
    finally:
        _EVAL_MODE.reset(token)


def _geometry(native_hw, size, mode):
    """PIL crop (integer edges) followed by bilinear resize; xy pixel centres."""
    h, w = map(int, native_hw)
    oh, ow = map(int, size)
    if min(h, w, oh, ow) <= 0:
        raise ValueError("RGB dimensions must be positive")
    cw, ch = w, h
    if _mode(mode) == "center_crop":
        if w * oh > h * ow:
            cw = max(1, round(h * ow / oh))
        else:
            ch = max(1, round(w * oh / ow))
    left, top = (w - cw)//2, (h - ch)//2
    sx, sy = ow/cw, oh/ch
    affine = torch.tensor([[sx, 0., sx*(.5-left)-.5],
                           [0., sy, sy*(.5-top)-.5], [0., 0., 1.]], dtype=torch.float32)
    return (left, top, left+cw, top+ch), affine


class _NativeRaster:
    def __init__(self, count, mode, size):
        self.count, self.mode, self.size = int(count), _mode(mode), tuple(map(int, size))
        if self.count <= 0:
            raise ValueError("An RGB window must contain at least one frame")
        self.pixels, self.native_hw, self.count_seen = None, None, 0

    def add(self, frame):
        if not isinstance(frame, Image.Image):
            a = np.asarray(frame)
            if a.dtype != np.uint8 or a.ndim != 3 or a.shape[-1] != 3:
                raise ValueError("Expected original uint8 RGB frames in [T,H,W,3]")
            frame = Image.fromarray(a)
        if frame.mode != "RGB":
            raise ValueError("Native RGB raster requires an RGB image")
        native_hw = frame.size[::-1]
        if self.pixels is None:
            self.native_hw = native_hw
            self.box, self.affine = _geometry(native_hw, self.size, self.mode)
            self.pixels = np.empty((self.count, 3, *self.size), dtype=np.uint8)
        if native_hw != self.native_hw or self.count_seen >= self.count:
            raise ValueError("Source dimensions or sample length changed during native RGB decode")
        # PIL's resize(box=...) reads the corresponding source rectangle
        # directly; identical sampling for all 61 frames, no low-res intermediate.
        output = frame.resize(self.size[::-1], Image.Resampling.BILINEAR, box=self.box)
        self.pixels[self.count_seen] = np.asarray(output).transpose(2, 0, 1)
        self.count_seen += 1

    def finish(self):
        if self.count_seen != self.count:
            raise ValueError(f"Expected {self.count} native decoded RGB frames; got {self.count_seen}")
        return torch.from_numpy(self.pixels), self.affine


def decoder_rgb_view(frames, *, mode="resize", size=DECODER_HW):
    """Native [T,H,W,3] uint8 or RGB PIL frames -> [T,3,H,W] uint8 and 3x3 pixel affine."""
    raster = _NativeRaster(len(frames), mode, size)
    for frame in frames:
        raster.add(frame)
    return raster.finish()


@contextmanager
def _capture_native(count, mode, size):
    if _CAPTURE.get() is not None:
        raise RuntimeError("Nested generation RGB captures would ambiguously assign target frames")
    raster = _NativeRaster(count, mode, size)
    token = _CAPTURE.set(raster)
    try:
        yield raster
    finally:
        _CAPTURE.reset(token)


def current_native_capture():
    """Optional per-window hook, scoped to this worker/thread and reset on error."""
    return _CAPTURE.get()


def choose_train_mode(seed, source, index):
    # Deterministic per-window resize/center_crop choice.
    raw = f"{PROTOCOL}:{int(seed)}:{source}:{int(index)}".encode()
    return ("resize", "center_crop")[hashlib.blake2b(raw, digest_size=1).digest()[0] & 1]
