"""Frozen native Wan2.1-I2V codec and first-image conditioning.

The visual architecture is reused from the locally vendored Wan/WDAM code
(see ``mobridge/vendor/wdam/LICENSE``). The conditioning and image preprocessing
follow Alibaba Wan2.1's ``image2video.py`` / ``modules/clip.py``. This wrapper
does not import the external Wan checkout or substitute the Wan2.2 VFM.
"""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .wan_vae import Wan22VAEWrapper, _freeze


DEFAULT_WAN21_I2V_PATH = (
    "weights/"
    "Wan2.1-I2V-14B-480P"
)
CLIP_FILENAME = "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"


def preprocess_wan21_clip(first_rgb: torch.Tensor) -> torch.Tensor:
    """Native tensor bicubic resize, [-1,1]→[0,1], CLIP normalization.

    There is no center crop, antialias override, clamp, or conversion through
    uint8/PIL. Out-of-range bicubic values are retained, as in native Wan.
    The caller's RGB tensor is never modified in place.
    """
    if first_rgb.ndim != 4 or first_rgb.shape[1] != 3:
        raise ValueError("CLIP first_rgb must be [B,3,H,W]")
    image = F.interpolate(first_rgb.float(), (224, 224), mode="bicubic", align_corners=False)
    image = image * 0.5 + 0.5
    mean = image.new_tensor((0.48145466, 0.4578275, 0.40821073))[None, :, None, None]
    std = image.new_tensor((0.26862954, 0.26130258, 0.27577711))[None, :, None, None]
    return (image - mean) / std


def wan21_first_frame_mask(latents: torch.Tensor, num_frames: int) -> torch.Tensor:
    """Native 4-channel packed first-frame mask, without a per-sample loop."""
    if num_frames < 1 or (num_frames - 1) % 4:
        raise ValueError("Wan2.1 frame count must be 1+4k")
    if latents.ndim != 5 or latents.shape[1] != 16:
        raise ValueError("Wan2.1 latents must be [B,16,T,H,W]")
    if latents.shape[2] != 1 + (num_frames - 1) // 4:
        raise ValueError("Wan2.1 latent time does not match RGB frame count")
    b, _, t, h, w = latents.shape
    # Repeating the first RGB mask four times before temporal packing gives
    # four ones at latent time zero, then only zeros at every later time.
    mask = latents.new_zeros(b, 4, t, h, w)
    mask[:, :, 0] = 1
    return mask


def _load_local_state(path: Path) -> dict[str, torch.Tensor]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing Wan2.1 conditioning checkpoint: {path}")
    # The release .pth files are torch zip archives. mmap avoids eagerly
    # duplicating the unused CLIP text tower's several-GB CPU storage.
    try:
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError as exc:
        if "mmap can only be used" not in str(exc):
            raise
        state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and len(state) == 1:
        for name in ("state_dict", "module", "model_state"):
            if name in state:
                state = state[name]
                break
    if not isinstance(state, dict) or not all(isinstance(x, torch.Tensor) for x in state.values()):
        raise ValueError(f"Expected a tensor state dictionary in {path}")
    return state


class _FloatLayerNorm(nn.LayerNorm):
    """Wan's CLIP normalizes in float32 even under CUDA autocast."""

    def forward(self, x):
        return F.layer_norm(x.float(), self.normalized_shape, self.weight.float(),
                            self.bias.float() if self.bias is not None else None,
                            self.eps).to(x.dtype)


def _float_clip_norms(module: nn.Module) -> None:
    for name, child in module.named_children():
        if isinstance(child, nn.LayerNorm):
            # State names and parameter tensors are unchanged.
            norm = _FloatLayerNorm(child.normalized_shape, eps=child.eps,
                                  elementwise_affine=child.elementwise_affine,
                                  device=child.weight.device, dtype=child.weight.dtype)
            norm.weight, norm.bias = child.weight, child.bias
            setattr(module, name, norm)
        else:
            _float_clip_norms(child)


class Wan21I2VCodec(Wan22VAEWrapper):
    """Wan2.1 generation codec; not a source of Q-Former VFM features.

    The legacy codec-shaped API is retained so decoding and first-frame
    callers can share existing code. Both returned ``encode_targets`` values
    are native Wan2.1 latents, never standardized. ``wan_vfm`` remains a
    separate Wan2.2 wrapper in the owning model.
    """

    latent_channels = 16
    spatial_downsample_factor = 8
    temporal_downsample_factor = 4

    def __init__(self, model_path: str = DEFAULT_WAN21_I2V_PATH,
                 device: str | torch.device = "cuda",
                 torch_dtype: str | torch.dtype = "bf16", encode_batch_size: int = 0,
                 clip_batch_size: int = 0, tiled: bool = False):
        if tiled:
            raise ValueError("Wan2.1 I2V training uses batched, non-tiled conditioning")
        super().__init__(model_id=model_path, device=device, torch_dtype=torch_dtype,
                         encode_batch_size=encode_batch_size, normalize_features=False,
                         tiled=False)
        self.model_path = str(Path(model_path))
        self.clip_batch_size = int(clip_batch_size)
        if self.clip_batch_size < 0:
            raise ValueError("clip_batch_size must be nonnegative")
        object.__setattr__(self, "_clip", None)

    def train(self, mode: bool = True):
        # These modules are unregistered by design, so explicitly reassert
        # eval even if the owning model switches back from evaluation.
        super().train(False)
        for module in (self._vae, self._clip):
            if module is not None:
                _freeze(module)
        return self

    def _load_vae(self):
        if self._vae is None:
            from mobridge.models.wan22.wan_video_vae import WanVideoVAE

            codec = WanVideoVAE(z_dim=16)
            state = _load_local_state(Path(self.model_path) / "Wan2.1_VAE.pth")
            if all(key.startswith("model.") for key in state):
                converted = state
            else:
                converted = WanVideoVAE.state_dict_converter().from_civitai(state)
            codec.load_state_dict(converted, strict=True)
            self._store_unregistered_vae(codec.to(device=self.device, dtype=self.torch_dtype))
        return self._vae

    def _store_unregistered_clip(self, clip: nn.Module):
        """Inject a frozen visual tower (also used by lightweight CPU tests)."""
        object.__setattr__(self, "_clip", _freeze(clip))

    def _load_clip(self):
        if self._clip is None:
            from mobridge.vendor.wdam.model.video_backbone.wan.models.image_encoder import VisionTransformer

            # Instantiate only CLIP's visual branch. Native I2V never uses the
            # checkpoint's XLM-R text encoder: language is supplied by T5.
            with torch.device("meta"):
                visual = VisionTransformer(
                    image_size=224, patch_size=14, dim=1280, mlp_ratio=4,
                    out_dim=1024, num_heads=16, num_layers=32, pool_type="token",
                    pre_norm=True, post_norm=False, activation="gelu",
                    attn_dropout=0., proj_dropout=0., embedding_dropout=0., norm_eps=1e-5)
            state = _load_local_state(Path(self.model_path) / CLIP_FILENAME)
            # Known unused official text branch and logit scale are ignored;
            # every visual tensor must still match strictly.
            unexpected = [key for key in state if not key.startswith(("visual.", "textual."))
                          and key not in {"log_scale", "logit_bias"}]
            if unexpected:
                raise ValueError(f"Unexpected CLIP checkpoint keys: {unexpected[:10]}")
            visual_state = {key[len("visual."):]: value for key, value in state.items()
                            if key.startswith("visual.")}
            visual.load_state_dict(visual_state, strict=True, assign=True)
            visual = visual.to(device=self.device, dtype=torch.float32)
            _float_clip_norms(visual)
            self._store_unregistered_clip(visual)
        return self._clip

    def materialize_for_training(self) -> nn.Module:
        codec = self._load_vae()
        self._load_clip()
        return codec

    def _clear_codec_cache(self) -> None:
        # Wan2.1 clears causal convolution caches before each encode/decode,
        # but its encoder retains the final chunk afterwards. Those detached
        # tensors are no longer needed and otherwise survive the MoT backward.
        backbone = getattr(self._vae, "model", self._vae)
        clear = getattr(backbone, "clear_cache", None)
        if clear is not None:
            clear()

    @torch.no_grad()
    def _encode_video(self, video: torch.Tensor) -> torch.Tensor:
        try:
            return super()._encode_video(video)
        finally:
            self._clear_codec_cache()

    @torch.no_grad()
    def decode_latents_tensor(self, latents: torch.Tensor) -> torch.Tensor:
        try:
            return super().decode_latents_tensor(latents)
        finally:
            self._clear_codec_cache()

    @torch.no_grad()
    def encode_clip(self, first_rgb: torch.Tensor) -> torch.Tensor:
        visual = self._load_clip()
        pixels = preprocess_wan21_clip(first_rgb.to(self.device))
        size = self.clip_batch_size or len(pixels)
        if size < 1:
            raise ValueError("CLIP requires a nonempty batch")
        # Match native Wan: FP32 frozen visual weights with autocast execution.
        autocast = (torch.autocast(device_type="cuda", dtype=self.torch_dtype)
                    if self.device.type == "cuda" and self.torch_dtype != torch.float32
                    else nullcontext())
        with autocast:
            features = torch.cat([visual(chunk, use_31_block=True)
                                  for chunk in pixels.split(size)], dim=0)
        if features.shape != (len(pixels), 257, 1280):
            raise ValueError(f"Wan2.1 CLIP expected [B,257,1280], got {tuple(features.shape)}")
        return features.to(device=self.device, dtype=self.torch_dtype).detach()

    @torch.no_grad()
    def prepare_i2v_condition(self, first_rgb: torch.Tensor, num_frames: int) -> dict[str, torch.Tensor]:
        if first_rgb.ndim != 4 or first_rgb.shape[1] != 3 or len(first_rgb) < 1:
            raise ValueError("I2V first_rgb must be a nonempty [B,3,H,W] batch")
        if num_frames < 1 or (num_frames - 1) % 4:
            raise ValueError("Wan2.1 frame count must be 1+4k")
        b, _, h, w = first_rgb.shape
        if h % 8 or w % 8:
            raise ValueError("Wan2.1 image dimensions must be divisible by 8")
        first = first_rgb.to(device=self.device, dtype=self.torch_dtype)
        # Official y encodes the image followed by normalized RGB ZERO, not
        # black (-1). Never use GT future frames or mutate the input tensor.
        condition_rgb = first.new_zeros(b, 3, num_frames, h, w)
        condition_rgb[:, :, 0] = first
        encoded = self._encode_video(condition_rgb)
        if encoded.shape[-2:] != (h // 8, w // 8):
            raise ValueError("I2V codec returned the wrong spatial grid")
        mask = wan21_first_frame_mask(encoded, num_frames)
        return {"i2v_condition": torch.cat((mask, encoded), dim=1),
                "clip_feature": self.encode_clip(first_rgb)}

    @torch.no_grad()
    def encode_targets_with_i2v_condition(
        self, obs: torch.Tensor, future_obs: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Encode target and native zero-future condition in one codec batch.

        The two streams share only the *decoder* first RGB. Future target
        pixels are never copied into the image condition. VAE convolutions
        are independent across the batch dimension; no RNG, normalization,
        CLIP protocol or checkpoint parameter changes are introduced here.
        ``encode_batch_size`` still limits the enlarged 2B batch, including
        explicit serial encoding. Wan2.2 Q-Former features are not involved.
        """
        if obs.ndim != 4 or future_obs.ndim != 5 or obs.shape[1] != 3 or len(obs) < 1:
            raise ValueError("Expected nonempty obs[B,3,H,W] and future_obs[B,T,3,H,W]")
        if (future_obs.shape[0] != len(obs)
                or tuple(future_obs.shape[2:]) != tuple(obs.shape[1:])):
            raise ValueError("I2V target/first-frame batch and spatial dimensions must match")
        b, _, h, w = obs.shape
        frames = future_obs.shape[1] + 1
        if (frames - 1) % 4:
            raise ValueError("Wan2.1 frame count must be 1+4k")
        if h % 8 or w % 8:
            raise ValueError("Wan2.1 image dimensions must be divisible by 8")
        first = obs.to(device=self.device, dtype=self.torch_dtype)
        future = future_obs.to(device=self.device, dtype=self.torch_dtype).transpose(1, 2)
        target_rgb = torch.cat((first[:, :, None], future), dim=2)
        condition_rgb = torch.zeros_like(target_rgb)
        condition_rgb[:, :, 0] = first
        paired = self._encode_video(torch.cat((target_rgb, condition_rgb), dim=0))
        target, condition = paired.split(b, dim=0)
        if condition.shape[-2:] != (h // 8, w // 8):
            raise ValueError("I2V codec returned the wrong spatial grid")
        mask = wan21_first_frame_mask(condition, frames)
        return target, {"i2v_condition": torch.cat((mask, condition), dim=1),
                        "clip_feature": self.encode_clip(obs)}
