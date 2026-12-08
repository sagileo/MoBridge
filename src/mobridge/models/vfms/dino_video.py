from __future__ import annotations

import gc
import importlib
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .feature_normalizer import ChannelFeatureStandardizer


class DinoVideoWrapper(nn.Module):
    """Frozen causal DINO-Video patch tokens for the Stage-I Q-Former.

    The external LingBot-VLA teacher is loaded lazily and kept outside the
    registered module tree, so its frozen weights are not copied into MoBridge
    checkpoints.  Unlike LingBot's future-feature distillation helper, this
    wrapper retains patch tokens for every input frame.
    """

    feature_dim = 1024

    def __init__(
        self,
        *,
        repo_path: str = "external/lingbot-vla-v2",
        weights_path: str = "external/lingbot-vla-v2/lingbot-vla/dino_video/teacher_step_10000.pth",
        config_path: str = "external/lingbot-vla-v2/lingbot-vla/dino_video/config.yaml",
        attention_mode: str = "flex_block_causal",
        input_size: int = 256,
        n_blocks: int = 1,
        feature_dim: int = 1024,
        batch_chunk_size: int = 0,
        effective_fps: float | None = 1.0,
        use_warmup_frame: bool = True,
        normalize_features: bool = False,
        stats_path: str | None = None,
        normalization_eps: float = 1.0e-6,
        device: str | torch.device = "cuda",
    ) -> None:
        super().__init__()
        self.repo_path = str(repo_path)
        self.weights_path = str(weights_path)
        self.config_path = str(config_path)
        self.attention_mode = str(attention_mode)
        self.input_size = int(input_size)
        self.n_blocks = int(n_blocks)
        self.feature_dim = int(feature_dim)
        self.batch_chunk_size = int(batch_chunk_size)
        self.effective_fps = (
            None if effective_fps is None else float(effective_fps)
        )
        self.use_warmup_frame = bool(use_warmup_frame)
        self.device = torch.device(device)
        if self.input_size <= 0:
            raise ValueError("DINO-Video input_size must be positive")
        if self.n_blocks <= 0:
            raise ValueError("DINO-Video n_blocks must be positive")
        if self.feature_dim <= 0:
            raise ValueError("DINO-Video feature_dim must be positive")
        # 0 batches the actual input, including a smaller final microbatch.
        if self.batch_chunk_size < 0:
            raise ValueError("DINO-Video batch_chunk_size must be nonnegative")
        if self.effective_fps is not None and self.effective_fps <= 0:
            raise ValueError("DINO-Video effective_fps must be positive")
        self.feature_standardizer = ChannelFeatureStandardizer(
            enabled=normalize_features,
            stats_path=stats_path,
            eps=normalization_eps,
        )
        self._teacher = None

    def _load_teacher(self):
        if self._teacher is not None:
            return self._teacher
        repo = Path(self.repo_path).expanduser().resolve()
        weights = Path(self.weights_path).expanduser().resolve()
        config = Path(self.config_path).expanduser().resolve()
        if not repo.is_dir():
            raise FileNotFoundError(f"LingBot-VLA repository not found: {repo}")
        if not weights.is_file():
            raise FileNotFoundError(f"DINO-Video checkpoint not found: {weights}")
        if not config.is_file():
            raise FileNotFoundError(f"DINO-Video config not found: {config}")

        repo_str = str(repo)
        sys.path.insert(0, repo_str)
        try:
            module = importlib.import_module(
                "lingbotvla.models.vla.vision_models.dino_video"
            )
        finally:
            if sys.path and sys.path[0] == repo_str:
                sys.path.pop(0)
            else:
                try:
                    sys.path.remove(repo_str)
                except ValueError:
                    pass
        module_path = Path(module.__file__).resolve()
        if repo not in module_path.parents:
            raise ImportError(
                "Resolved DINO-Video implementation outside the configured repo: "
                f"module={module_path}, repo={repo}"
            )
        teacher = module.build_dino_video_teacher(
            {
                "ckpt_path": str(weights),
                "config_path": str(config),
                "attention_mode": self.attention_mode,
                "input_size": self.input_size,
                "n_blocks": self.n_blocks,
                "device": str(self.device),
                "effective_fps": self.effective_fps,
            }
        )
        actual_dim = int(teacher.info["embed_dim"])
        if actual_dim != self.feature_dim:
            raise ValueError(
                "DINO-Video feature dim mismatch: "
                f"configured={self.feature_dim}, checkpoint={actual_dim}"
            )
        teacher.eval().requires_grad_(False)
        # Frozen external weights are reconstructed from weights_path and must
        # not be serialized in MoBridge/DeepSpeed checkpoints.
        object.__setattr__(self, "_teacher", teacher)
        gc.collect()
        return teacher

    def _prepare_video(
        self, obs: torch.Tensor, future_obs: torch.Tensor
    ) -> torch.Tensor:
        if obs.ndim != 4 or future_obs.ndim != 5:
            raise ValueError(
                "expected obs [B,C,H,W] and future_obs [B,T,C,H,W], got "
                f"{tuple(obs.shape)} {tuple(future_obs.shape)}"
            )
        video = torch.cat([obs.unsqueeze(1), future_obs], dim=1)
        batch, frames, channels, height, width = video.shape
        if channels != 3:
            raise ValueError(f"DINO-Video expects RGB input, got C={channels}")
        flat = video.reshape(batch * frames, channels, height, width).float()
        flat = (flat + 1.0) * 0.5
        if (height, width) != (self.input_size, self.input_size):
            flat = F.interpolate(
                flat,
                size=(self.input_size, self.input_size),
                mode="bilinear",
                align_corners=False,
            )
        mean = torch.tensor(
            [0.485, 0.456, 0.406], device=flat.device, dtype=flat.dtype
        ).view(1, 3, 1, 1)
        std = torch.tensor(
            [0.229, 0.224, 0.225], device=flat.device, dtype=flat.dtype
        ).view(1, 3, 1, 1)
        video = ((flat - mean) / std).reshape(
            batch, frames, channels, self.input_size, self.input_size
        )
        if self.use_warmup_frame:
            video = torch.cat([video[:, :1], video], dim=1)
        return video.permute(0, 2, 1, 3, 4).contiguous()

    @torch.no_grad()
    def forward(self, obs: torch.Tensor, future_obs: torch.Tensor) -> torch.Tensor:
        teacher = self._load_teacher()
        video = self._prepare_video(obs, future_obs)
        chunk_size = self.batch_chunk_size or int(video.shape[0])
        if int(video.shape[0]) == 0:
            raise ValueError("DINO-Video requires a nonempty batch")
        outputs = []
        for start in range(0, int(video.shape[0]), chunk_size):
            chunk = video[start : start + chunk_size].to(
                device=self.device, dtype=torch.bfloat16
            )
            encoded_layers = teacher.adapter.get_intermediate_layers(
                chunk,
                n=self.n_blocks,
                norm=True,
                fps=self.effective_fps,
            )
            encoded = encoded_layers[-1]
            if not isinstance(encoded, torch.Tensor) or encoded.ndim != 3:
                raise ValueError(
                    "DINO-Video encoder must return [B,N,C] tokens, got "
                    f"{type(encoded).__name__} "
                    f"{getattr(encoded, 'shape', None)}"
                )
            frames = int(chunk.shape[2])
            if int(encoded.shape[1]) % frames != 0:
                raise ValueError(
                    "DINO-Video token count must be divisible by frame count: "
                    f"tokens={encoded.shape[1]}, frames={frames}"
                )
            if int(encoded.shape[-1]) != self.feature_dim:
                raise ValueError(
                    "DINO-Video feature dim mismatch: "
                    f"expected={self.feature_dim}, got={encoded.shape[-1]}"
                )
            tokens_per_frame = int(encoded.shape[1]) // frames
            encoded = encoded.reshape(
                encoded.shape[0], frames, tokens_per_frame, self.feature_dim
            )
            if self.use_warmup_frame:
                encoded = encoded[:, 1:]
            outputs.append(encoded.flatten(1, 2).to(dtype=torch.bfloat16))
        features = torch.cat(outputs, dim=0)
        return self.feature_standardizer(features, channel_dim=-1)
