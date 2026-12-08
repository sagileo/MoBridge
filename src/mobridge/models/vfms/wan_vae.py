from __future__ import annotations

import warnings
from typing import Any

import torch
from torch import nn
from PIL import Image

from .feature_normalizer import ChannelFeatureStandardizer


def _freeze(module: nn.Module) -> nn.Module:
    module.eval()
    for param in module.parameters():
        param.requires_grad = False
    return module


class Wan22VAEWrapper(nn.Module):
    """Frozen Wan2.2 VAE wrapper using FastWAM's loader and tensor contract."""

    def __init__(
        self,
        fastwam_src: str | None = None,
        model_id: str = "Wan-AI/Wan2.2-TI2V-5B",
        tokenizer_model_id: str = "Wan-AI/Wan2.1-T2V-1.3B",
        redirect_common_files: bool = True,
        device: str | torch.device = "cuda",
        torch_dtype: str | torch.dtype = "bf16",
        tiled: bool = False,
        normalize_features: bool = False,
        stats_path: str | None = None,
        normalization_eps: float = 1.0e-6,
        encode_batch_size: int = 0,
        encoder_only: bool = False,
    ):
        super().__init__()
        if fastwam_src is not None:
            warnings.warn(
                "fastwam_src is deprecated and ignored; the Wan VAE loader is bundled with MoBridge.",
                DeprecationWarning,
                stacklevel=2,
            )
        self.model_id = str(model_id)
        self.tokenizer_model_id = str(tokenizer_model_id)
        self.redirect_common_files = bool(redirect_common_files)
        self.device = torch.device(device)
        self.torch_dtype = self._parse_dtype(torch_dtype)
        self.tiled = bool(tiled)
        # Opt-in for Wan2.2 used only as a VFM beside a separate generation
        # codec. Keep decoder weights on CPU, including during initial load.
        self.encoder_only = bool(encoder_only)
        # Default to the actual incoming microbatch; positive values cap memory.
        # Explicit 1 preserves the historical serial path.
        self.encode_batch_size = int(encode_batch_size)
        if self.encode_batch_size < 0:
            raise ValueError("encode_batch_size must be nonnegative")
        self.target_includes_current_frame = True
        self.feature_standardizer = ChannelFeatureStandardizer(
            enabled=normalize_features,
            stats_path=stats_path,
            eps=normalization_eps,
        )
        # The Wan VAE is an inference-only codec, not part of the trainable
        # Stage-I module topology.  Keep it outside nn.Module's registration
        # tree so DeepSpeed does not allocate ZeRO bookkeeping/communication
        # for it and full-state checkpoints do not try to persist it.
        object.__setattr__(self, "_vae", None)

    @staticmethod
    def _parse_dtype(dtype: str | torch.dtype) -> torch.dtype:
        if isinstance(dtype, torch.dtype):
            return dtype
        key = str(dtype).lower()
        if key in {"bf16", "bfloat16"}:
            return torch.bfloat16
        if key in {"fp16", "float16", "half"}:
            return torch.float16
        if key in {"fp32", "float32", "float"}:
            return torch.float32
        raise ValueError(f"unsupported Wan VAE dtype: {dtype!r}")

    def _load_vae(self):
        if self._vae is not None:
            return self._vae
        from mobridge.models.wan22.helpers.loader import load_wan22_ti2v_5b_components

        components = load_wan22_ti2v_5b_components(
            device="cpu" if self.encoder_only else str(self.device),
            torch_dtype=self.torch_dtype,
            model_id=self.model_id,
            tokenizer_model_id=self.tokenizer_model_id,
            redirect_common_files=self.redirect_common_files,
            dit_config=None,
            load_video_dit=False,
            load_text_encoder=False,
            load_vae=True,
        )
        if components.vae is None:
            raise RuntimeError("FastWAM loader did not return a Wan VAE")
        self._store_unregistered_vae(components.vae)
        return self._vae

    def _store_unregistered_vae(self, vae: nn.Module) -> None:
        if self.encoder_only:
            backbone = getattr(vae, "model", None)
            required = ("encoder", "conv1", "decoder", "conv2")
            if backbone is None or any(not isinstance(getattr(backbone, key, None), nn.Module)
                                       for key in required):
                raise ValueError("encoder_only requires a Wan VAE with encoder/conv1/decoder/conv2")
            # Do not call vae.to(device): that would briefly put the entire
            # unused decoder on GPU and defeat the startup-peak reduction.
            for name in ("decoder", "conv2"):
                getattr(backbone, name).to(device="cpu", dtype=self.torch_dtype)
            for name in ("encoder", "conv1"):
                getattr(backbone, name).to(device=self.device, dtype=self.torch_dtype)
        object.__setattr__(self, "_vae", _freeze(vae))

    def materialize_for_training(self) -> nn.Module:
        """Load the frozen codec without adding it to the module state tree."""
        return self._load_vae()

    @torch.no_grad()
    def encode_targets(self, obs: torch.Tensor, future_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if obs.ndim != 4 or future_obs.ndim != 5:
            raise ValueError(
                f"expected obs [B,C,H,W] and future_obs [B,T,C,H,W], got {tuple(obs.shape)} {tuple(future_obs.shape)}"
            )
        video = torch.cat([obs.unsqueeze(2), future_obs.transpose(1, 2)], dim=2)
        latents = self._encode_video(video)
        # Normalization is only for the frozen-VFM memory consumed by Q-Former.
        # Video flow matching and inference must remain in the native Wan VAE
        # latent space.
        features = self.feature_standardizer(latents, channel_dim=1)
        return features, latents

    def _encode_video(self, video: torch.Tensor) -> torch.Tensor:
        """Apply the same batch policy to full clips and REPA first frames."""
        if len(video) == 0:
            raise ValueError("Wan VAE requires a nonempty batch")
        vae = self._load_vae()
        video = video.to(device=self.device, dtype=self.torch_dtype)
        if self.encode_batch_size != 1 and not self.tiled:
            size = self.encode_batch_size or len(video)
            return torch.cat([
                vae.batch_encode(chunk, device=self.device)
                for chunk in video.split(size)
            ], dim=0)
        return vae.encode(video, device=self.device, tiled=self.tiled)

    @torch.no_grad()
    def encode_video_with_current(self, obs: torch.Tensor, future_obs: torch.Tensor) -> torch.Tensor:
        features, _ = self.encode_targets(obs, future_obs)
        return features

    @torch.no_grad()
    def encode_future(self, future_obs: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("FastWAMWanVAEWrapper requires current obs; call encode_targets(obs, future_obs).")

    @torch.no_grad()
    def encode_first_frame(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.ndim != 4:
            raise ValueError(f"expected obs [B,C,H,W], got {tuple(obs.shape)}")
        return self._encode_video(obs.unsqueeze(2))

    @torch.no_grad()
    def decode_latents_tensor(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode native Wan latents to a batched ``[-1,1]`` RGB tensor."""
        if self.encoder_only:
            raise RuntimeError("encoder_only Wan VFM cannot decode; use the generation codec")
        vae = self._load_vae()
        video_tensor = vae.decode(
            latents.to(device=self.device, dtype=self.torch_dtype),
            device=self.device,
            tiled=self.tiled,
        )
        if video_tensor.ndim != 5:
            raise ValueError(f"Wan VAE decode must return [B,C,T,H,W], got {tuple(video_tensor.shape)}")
        return video_tensor.detach().clamp(-1, 1)

    @torch.no_grad()
    def decode_latents(self, latents: torch.Tensor) -> list[Image.Image]:
        video_tensor = self.decode_latents_tensor(latents)
        if video_tensor.shape[0] != 1:
            raise ValueError(f"decode_latents currently expects B=1 for visualization, got {video_tensor.shape[0]}")
        video_tensor = video_tensor.squeeze(0).detach().float().clamp(-1, 1)
        video_tensor = ((video_tensor + 1.0) * 127.5).to(torch.uint8).cpu()
        frames = []
        for t in range(video_tensor.shape[1]):
            frame = video_tensor[:, t].permute(1, 2, 0).numpy()
            frames.append(Image.fromarray(frame))
        return frames


# Historical public name retained for old configs/imports.
FastWAMWanVAEWrapper = Wan22VAEWrapper
