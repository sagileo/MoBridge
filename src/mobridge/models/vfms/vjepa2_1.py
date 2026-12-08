from __future__ import annotations

import gc
import importlib
import sys
import types
from pathlib import Path

import torch
from torch import nn

from .feature_normalizer import ChannelFeatureStandardizer


def _parse_dtype(value: str | torch.dtype) -> torch.dtype:
    if isinstance(value, torch.dtype):
        return value
    name = str(value).strip().lower().replace("torch.", "")
    aliases = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if name not in aliases:
        raise ValueError(f"Unsupported V-JEPA 2.1 dtype: {value!r}")
    return aliases[name]


class VJEPA21Wrapper(nn.Module):
    """Frozen V-JEPA 2.1 ViT-G video tokens for the Stage-I Q-Former."""

    feature_dim = 1664

    def __init__(
        self,
        *,
        repo_path: str = "external/vjepa2",
        weights_path: str = "external/vjepa2/ckpt/vjepa2_1_vitG_384.pt",
        checkpoint_key: str = "target_encoder",
        image_size: int = 384,
        num_frames: int = 64,
        patch_size: int = 16,
        tubelet_size: int = 2,
        feature_dim: int = 1664,
        batch_chunk_size: int = 0,
        torch_dtype: str | torch.dtype = "bf16",
        normalize_features: bool = False,
        stats_path: str | None = None,
        normalization_eps: float = 1.0e-6,
        device: str | torch.device = "cuda",
    ):
        super().__init__()
        self.repo_path = str(repo_path)
        self.weights_path = str(weights_path)
        self.checkpoint_key = str(checkpoint_key)
        self.image_size = int(image_size)
        self.num_frames = int(num_frames)
        self.patch_size = int(patch_size)
        self.tubelet_size = int(tubelet_size)
        self.feature_dim = int(feature_dim)
        self.batch_chunk_size = int(batch_chunk_size)
        self.torch_dtype = _parse_dtype(torch_dtype)
        self.device = torch.device(device)
        if self.feature_dim != 1664:
            raise ValueError(
                "V-JEPA 2.1 ViT-G emits 1664-D tokens; "
                f"got feature_dim={self.feature_dim}"
            )
        if self.patch_size <= 0 or self.tubelet_size <= 0:
            raise ValueError("patch_size and tubelet_size must be positive")
        # 0 means the actual incoming batch, not a fixed training batch size.
        if self.batch_chunk_size < 0:
            raise ValueError("batch_chunk_size must be nonnegative")
        self.feature_standardizer = ChannelFeatureStandardizer(
            enabled=normalize_features,
            stats_path=stats_path,
            eps=normalization_eps,
        )
        self._encoder = None

    @staticmethod
    def _clean_checkpoint_key(key: str) -> str:
        return str(key).replace("module.", "").replace("backbone.", "")

    def _import_encoder_factory(self):
        repo = Path(self.repo_path).expanduser().resolve()
        if not repo.is_dir():
            raise FileNotFoundError(f"V-JEPA 2 repository not found: {repo}")
        repo_str = str(repo)
        temporary_modules = []
        try:
            importlib.import_module("timm.models.layers")
        except ModuleNotFoundError:
            def drop_path(
                value: torch.Tensor,
                drop_prob: float = 0.0,
                training: bool = False,
                scale_by_keep: bool = True,
            ) -> torch.Tensor:
                if float(drop_prob or 0.0) == 0.0 or not training:
                    return value
                keep_prob = 1.0 - float(drop_prob)
                shape = (value.shape[0],) + (1,) * (value.ndim - 1)
                random_tensor = value.new_empty(shape).bernoulli_(keep_prob)
                if keep_prob > 0.0 and scale_by_keep:
                    random_tensor.div_(keep_prob)
                return value * random_tensor

            timm_module = types.ModuleType("timm")
            models_module = types.ModuleType("timm.models")
            layers_module = types.ModuleType("timm.models.layers")
            layers_module.drop_path = drop_path
            models_module.layers = layers_module
            timm_module.models = models_module
            for name, module in (
                ("timm", timm_module),
                ("timm.models", models_module),
                ("timm.models.layers", layers_module),
            ):
                sys.modules[name] = module
                temporary_modules.append(name)
        sys.path.insert(0, repo_str)
        try:
            module = importlib.import_module(
                "app.vjepa_2_1.models.vision_transformer"
            )
        finally:
            if sys.path and sys.path[0] == repo_str:
                sys.path.pop(0)
            else:
                try:
                    sys.path.remove(repo_str)
                except ValueError:
                    pass
            for name in reversed(temporary_modules):
                sys.modules.pop(name, None)
        module_path = Path(module.__file__).resolve()
        if repo not in module_path.parents:
            raise ImportError(
                "Resolved V-JEPA 2.1 implementation outside the configured repo: "
                f"module={module_path}, repo={repo}"
            )
        return module.vit_gigantic_xformers

    def _load_encoder(self) -> nn.Module:
        if self._encoder is not None:
            return self._encoder
        checkpoint_path = Path(self.weights_path).expanduser().resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"V-JEPA 2.1 checkpoint not found: {checkpoint_path}"
            )

        factory = self._import_encoder_factory()
        previous_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(self.torch_dtype)
            with torch.device(self.device):
                encoder = factory(
                    patch_size=self.patch_size,
                    img_size=(self.image_size, self.image_size),
                    num_frames=self.num_frames,
                    tubelet_size=self.tubelet_size,
                    use_sdpa=True,
                    use_SiLU=False,
                    wide_SiLU=True,
                    uniform_power=False,
                    use_rope=True,
                    img_temporal_dim_size=1,
                    interpolate_rope=True,
                )
        finally:
            torch.set_default_dtype(previous_dtype)

        load_kwargs = {"map_location": "cpu", "weights_only": True}
        try:
            payload = torch.load(checkpoint_path, mmap=True, **load_kwargs)
        except TypeError:
            payload = torch.load(checkpoint_path, **load_kwargs)
        if self.checkpoint_key not in payload:
            raise KeyError(
                f"V-JEPA checkpoint lacks {self.checkpoint_key!r}; "
                f"available={list(payload.keys())}"
            )
        state = {
            self._clean_checkpoint_key(key): value
            for key, value in payload[self.checkpoint_key].items()
        }
        encoder.load_state_dict(state, strict=True)
        encoder.eval().requires_grad_(False)
        # The frozen external backbone is reconstructed from ``weights_path``
        # and must not be replicated into MoBridge/DeepSpeed checkpoints. Keep it
        # outside this wrapper's registered module tree, matching its role as
        # an inference-only feature service.
        object.__setattr__(self, "_encoder", encoder)
        del state, payload
        gc.collect()
        return encoder

    def _prepare_video(
        self, obs: torch.Tensor, future_obs: torch.Tensor
    ) -> torch.Tensor:
        if obs.ndim != 4 or future_obs.ndim != 5:
            raise ValueError(
                "expected obs [B,C,H,W] and future_obs [B,T,C,H,W], got "
                f"{tuple(obs.shape)} {tuple(future_obs.shape)}"
            )
        video = torch.cat([obs.unsqueeze(1), future_obs], dim=1)
        height, width = int(video.shape[-2]), int(video.shape[-1])
        if height % self.patch_size != 0 or width % self.patch_size != 0:
            raise ValueError(
                "V-JEPA 2.1 expects patch-aligned H/W multiples of "
                f"{self.patch_size}, got {(height, width)}"
            )
        pad_frames = (-int(video.shape[1])) % self.tubelet_size
        if pad_frames:
            video = torch.cat(
                [video, video[:, -1:].expand(-1, pad_frames, -1, -1, -1)],
                dim=1,
            )
        video = (video.float() + 1.0) * 0.5
        mean = torch.tensor(
            [0.485, 0.456, 0.406], device=video.device, dtype=video.dtype
        ).view(1, 1, 3, 1, 1)
        std = torch.tensor(
            [0.229, 0.224, 0.225], device=video.device, dtype=video.dtype
        ).view(1, 1, 3, 1, 1)
        return ((video - mean) / std).permute(0, 2, 1, 3, 4)

    @torch.no_grad()
    def forward(self, obs: torch.Tensor, future_obs: torch.Tensor) -> torch.Tensor:
        encoder = self._load_encoder()
        video = self._prepare_video(obs, future_obs)
        chunk_size = self.batch_chunk_size or int(video.shape[0])
        if int(video.shape[0]) == 0:
            raise ValueError("V-JEPA requires a nonempty batch")
        outputs = []
        for start in range(0, int(video.shape[0]), chunk_size):
            chunk = video[start : start + chunk_size].to(
                device=self.device, dtype=self.torch_dtype
            )
            autocast_enabled = (
                self.device.type == "cuda"
                and self.torch_dtype in {torch.float16, torch.bfloat16}
            )
            with torch.autocast(
                device_type=self.device.type,
                dtype=self.torch_dtype,
                enabled=autocast_enabled,
            ):
                encoded = encoder(chunk)
            if not isinstance(encoded, torch.Tensor) or encoded.ndim != 3:
                raise ValueError(
                    "V-JEPA 2.1 encoder must return [B,N,C] tokens, got "
                    f"{type(encoded).__name__} "
                    f"{getattr(encoded, 'shape', None)}"
                )
            if int(encoded.shape[-1]) != self.feature_dim:
                raise ValueError(
                    "V-JEPA 2.1 feature dim mismatch: "
                    f"expected={self.feature_dim}, got={encoded.shape[-1]}"
                )
            outputs.append(encoded.to(dtype=self.torch_dtype))
        features = torch.cat(outputs, dim=0)
        return self.feature_standardizer(features, channel_dim=-1)
