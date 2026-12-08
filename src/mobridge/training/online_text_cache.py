from __future__ import annotations

import hashlib
import logging
import os
import re
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch


logger = logging.getLogger(__name__)


def _encoder_id(model_id: str) -> str:
    base = str(model_id).split("/")[-1]
    return re.sub(r"[^a-z0-9]+", "", base.lower()) or "textenc"


class OnlineTextEmbeddingCache:
    """Resolve prompt embeddings from a persistent cache, encoding misses online.

    The encoder is loaded lazily in the trainer process, never in DataLoader
    workers. Cache publication uses an atomic rename so independent ranks and
    nodes may safely race on the same prompt. An optional process-local CPU LRU
    skips persistent-cache reads for recently used prompts.
    """

    def __init__(self, cfg: Any, *, device: torch.device | str) -> None:
        self.enabled = bool(cfg.get("enabled", False))
        self.precomputed_only = bool(cfg.get("precomputed_only", False))
        # Opt-in for large backbones: retain the lazy online fallback without
        # keeping frozen T5 weights on the accelerator after a cache miss.
        self.offload_encoder = bool(cfg.get("offload_encoder", False))
        cache_dir_value = cfg.get("cache_dir")
        self.cache_dir = Path(str(cache_dir_value or "."))
        self.context_len = int(cfg.get("context_len", 128))
        # Historical tasks expose zero-padded rows to cross-attention. New
        # OpenWAM parity tasks opt into masking those rows instead.
        self.text_padding_visible = bool(cfg.get("text_padding_visible", True))
        # 0 encodes all distinct cache misses in the current microbatch together.
        # Positive values retain an explicit memory-limiting chunk size.
        self.batch_size = int(cfg.get("batch_size", 0))
        self.memory_cache_size = int(cfg.get("memory_cache_size", 0))
        # Legacy per-prompt .pt reads can otherwise serialize shared-filesystem
        # latency in the trainer. Keep the historical single-reader default;
        # this only parallelizes CPU reads, never lazy T5/CUDA work.
        self.read_workers = int(cfg.get("read_workers", 1))
        self.model_id = str(cfg.get("model_id", "Wan-AI/Wan2.2-TI2V-5B"))
        self.tokenizer_model_id = str(
            cfg.get("tokenizer_model_id", "Wan-AI/Wan2.1-T2V-1.3B")
        )
        self.redirect_common_files = bool(cfg.get("redirect_common_files", True))
        sharded_cfg = cfg.get("sharded", {}) or {}
        self.sharded_enabled = bool(sharded_cfg.get("enabled", False))
        self.sharded_cache_dir = Path(str(sharded_cfg.get("cache_dir", ".")))
        self.sharded_num_shards = int(sharded_cfg.get("num_shards", 16))
        self.sharded_read_workers = int(sharded_cfg.get("read_workers", 4))
        configured_device = str(cfg.get("device", "cuda"))
        self.device = torch.device(device if configured_device == "cuda" else configured_device)
        self.dtype = torch.bfloat16
        self.encoder_id = _encoder_id(self.model_id)
        self._text_encoder = None
        self._tokenizer = None
        self._sharded_reader = None
        self._legacy_read_pool = None
        self._sharded_unavailable = False
        self._warned_missing_prompts = False
        self.cache_hits = 0
        self.memory_cache_hits = 0
        self.cache_misses = 0
        self._memory_cache: OrderedDict[str, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        if not self.enabled:
            return
        if cache_dir_value in (None, ""):
            raise ValueError("online_text_embedding_cache.cache_dir is required")
        if self.context_len <= 0:
            raise ValueError("online text cache context_len must be positive")
        if self.batch_size < 0:
            raise ValueError("online text cache batch_size must be nonnegative (0=full batch)")
        if self.memory_cache_size < 0:
            raise ValueError("online text cache memory_cache_size must be non-negative")
        if self.read_workers < 1:
            raise ValueError("online text cache read_workers must be positive")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Online text cache enabled: dir=%s context_len=%d encode_batch=%d device=%s memory_cache_size=%d read_workers=%d offload_encoder=%s",
            self.cache_dir,
            self.context_len,
            self.batch_size,
            self.device,
            self.memory_cache_size,
            self.read_workers,
            self.offload_encoder,
        )

    def _get_sharded_reader(self):
        return None

    def close(self) -> None:
        if self._legacy_read_pool is not None:
            self._legacy_read_pool.shutdown(wait=True)
            self._legacy_read_pool = None
        if self._sharded_reader is not None:
            self._sharded_reader.close()
            self._sharded_reader = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _path(self, prompt: str) -> Path:
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        return self.cache_dir / (
            f"{digest}.t5_len{self.context_len}.{self.encoder_id}.pt"
        )

    def _load_payload(self, path: Path) -> tuple[torch.Tensor, torch.Tensor]:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        context = payload.get("context")
        mask = payload.get("mask", payload.get("context_mask"))
        if context is None or mask is None:
            raise ValueError(f"Text cache lacks context/mask: {path}")
        if context.ndim != 2 or tuple(context.shape) != (self.context_len, 4096):
            raise ValueError(
                f"Unexpected cached context shape {tuple(context.shape)} in {path}; "
                f"expected ({self.context_len}, 4096)"
            )
        if mask.ndim != 1 or mask.shape[0] != self.context_len:
            raise ValueError(f"Unexpected cached mask shape {tuple(mask.shape)} in {path}")
        return context.to(dtype=self.dtype).contiguous(), mask.bool().contiguous()

    def _read_legacy(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor] | None:
        """CPU-only read; cache accounting and mutation stay on the caller."""
        path = self._path(prompt)
        return self._load_payload(path) if path.is_file() else None

    def _read_legacy_batch(
        self, prompts: list[str]
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor] | None]:
        if self.read_workers == 1 or len(prompts) <= 1:
            return {prompt: self._read_legacy(prompt) for prompt in prompts}
        if self._legacy_read_pool is None:
            self._legacy_read_pool = ThreadPoolExecutor(
                max_workers=self.read_workers, thread_name_prefix="text-cache-read"
            )
        # map preserves prompt/exception ordering. At most this microbatch's
        # distinct misses are in flight; no background lookahead or CUDA.
        return dict(zip(
            prompts, self._legacy_read_pool.map(self._read_legacy, prompts), strict=True
        ))

    def _remember(self, prompt: str, payload: tuple[torch.Tensor, torch.Tensor]) -> None:
        if self.memory_cache_size == 0:
            return
        context, mask = payload
        # Own compact CPU storage: an encoder output or shard view may otherwise
        # retain an entire batch. Tensor bytes per entry are context_len * 8193
        # (bf16 context plus bool mask), about 4 MiB at context_len=512.
        self._memory_cache[prompt] = (
            context.detach().to(device="cpu", dtype=self.dtype).clone().contiguous(),
            mask.detach().to(device="cpu", dtype=torch.bool).clone().contiguous(),
        )
        self._memory_cache.move_to_end(prompt)
        while len(self._memory_cache) > self.memory_cache_size:
            self._memory_cache.popitem(last=False)

    @staticmethod
    def _atomic_save(payload: dict[str, torch.Tensor], path: Path) -> None:
        temporary = path.parent / f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
        try:
            torch.save(payload, temporary)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def _load_encoder(self) -> None:
        if self._text_encoder is not None:
            return
        from mobridge.models.wan22.helpers.loader import (
            _load_registered_model,
            _resolve_configs,
        )
        from mobridge.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer

        local_dir = Path(self.model_id)
        local_t5 = local_dir / "models_t5_umt5-xxl-enc-bf16.pth"
        local_tok = Path(self.tokenizer_model_id) / "google/umt5-xxl"
        if local_t5.is_file() and local_tok.is_dir():
            t5_path = str(local_t5)
            tok_path = str(local_tok)
        else:
            _, text_config, _, tokenizer_config = _resolve_configs(
                model_id=self.model_id,
                tokenizer_model_id=self.tokenizer_model_id,
                redirect_common_files=self.redirect_common_files,
            )
            text_config.download_if_necessary()
            tokenizer_config.download_if_necessary()
            t5_path = text_config.path
            tok_path = tokenizer_config.path

        self._text_encoder = _load_registered_model(
            t5_path,
            "wan_video_text_encoder",
            torch_dtype=self.dtype,
            device="cpu" if self.offload_encoder else str(self.device),
        ).eval()
        self._text_encoder.requires_grad_(False)
        self._tokenizer = HuggingfaceTokenizer(
            name=tok_path,
            seq_len=self.context_len,
            clean="whitespace",
        )
        logger.info(
            "Loaded frozen Wan UMT5 text encoder on %s",
            "cpu" if self.offload_encoder else self.device,
        )

    def _move_encoder(self, device: torch.device | str) -> None:
        """Move only on a real device change; cache hits never call this."""
        assert self._text_encoder is not None
        target = torch.device(device)
        tensors = (*self._text_encoder.parameters(), *self._text_encoder.buffers())
        if any(tensor.device != target for tensor in tensors):
            self._text_encoder.to(device=target)

    @torch.no_grad()
    def resolve(self, prompts: list[str], *, allow_empty: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Resolve real prompts, or explicitly opt into empty-string CFG encoding.

        Training keeps rejecting absent/blank labels by default. The opt-in
        encodes the actual empty string through T5, not a zero tensor substitute.
        """
        if not self.enabled:
            raise RuntimeError("OnlineTextEmbeddingCache.resolve called while disabled")
        if not prompts or any(not isinstance(prompt, str) or (
            not prompt.strip() and not (allow_empty and prompt == "")
        ) for prompt in prompts):
            raise ValueError("Online text cache requires one non-empty prompt per sample")

        unique_prompts = list(dict.fromkeys(prompts))
        resolved: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        missing: list[str] = []
        uncached_prompts: list[str] = []
        for prompt in unique_prompts:
            if prompt in self._memory_cache:
                resolved[prompt] = self._memory_cache[prompt]
                self._memory_cache.move_to_end(prompt)
                self.cache_hits += 1
                self.memory_cache_hits += 1
            else:
                uncached_prompts.append(prompt)
        # Compact shards do not retain tokenizer padding masks. For the CFG
        # empty prompt use the mask-preserving legacy payload/online encoder.
        shard_prompts = [prompt for prompt in uncached_prompts if prompt != ""]
        sharded_reader = self._get_sharded_reader() if shard_prompts else None
        shard_payloads = (
            dict(zip(shard_prompts, sharded_reader.read_prompts(shard_prompts), strict=True))
            if sharded_reader is not None and shard_prompts else {}
        )
        sharded_contexts = [shard_payloads.get(prompt) for prompt in uncached_prompts]
        legacy_payloads = self._read_legacy_batch([
            prompt for prompt, context in zip(uncached_prompts, sharded_contexts, strict=True)
            if context is None
        ])
        for prompt, sharded_context in zip(uncached_prompts, sharded_contexts, strict=True):
            if sharded_context is not None:
                resolved[prompt] = (
                    sharded_context,
                    torch.ones(self.context_len, dtype=torch.bool),
                )
                self._remember(prompt, resolved[prompt])
                self.cache_hits += 1
                continue
            payload = legacy_payloads[prompt]
            if payload is not None:
                resolved[prompt] = payload
                self._remember(prompt, resolved[prompt])
                self.cache_hits += 1
            else:
                missing.append(prompt)

        if missing:
            if self.precomputed_only:
                examples = ", ".join(repr(prompt) for prompt in missing[:3])
                raise FileNotFoundError(
                    f"Precomputed text embedding cache is incomplete: missing={len(missing)} "
                    f"examples=[{examples}] cache_dir={self.cache_dir}. "
                    "Run scripts/prepare_text_cache.py or set precomputed_only=false."
                )
            if self.sharded_enabled and not self._warned_missing_prompts:
                examples = ", ".join(repr(prompt) for prompt in missing[:3])
                logger.warning(
                    "Text embeddings are missing from precomputed caches: "
                    "missing_in_batch=%d example_prompts=[%s]; "
                    "falling back to online encoding. Further miss warnings are suppressed.",
                    len(missing),
                    examples,
                )
                self._warned_missing_prompts = True
            self._load_encoder()
            assert self._tokenizer is not None and self._text_encoder is not None
            encode_batch_size = self.batch_size or len(missing)
            try:
                if self.offload_encoder:
                    self._move_encoder(self.device)
                for start in range(0, len(missing), encode_batch_size):
                    batch_prompts = missing[start : start + encode_batch_size]
                    ids, mask = self._tokenizer(
                        batch_prompts, return_mask=True, add_special_tokens=True
                    )
                    ids = ids.to(self.device)
                    mask = mask.to(device=self.device, dtype=torch.bool)
                    context = self._text_encoder(ids, mask)
                    for index, prompt in enumerate(batch_prompts):
                        context_i = context[index].detach().to(
                            device="cpu", dtype=self.dtype
                        ).contiguous()
                        mask_i = mask[index].detach().to(device="cpu").contiguous()
                        payload = {"context": context_i, "mask": mask_i}
                        self._atomic_save(payload, self._path(prompt))
                        resolved[prompt] = (context_i, mask_i)
                        self._remember(prompt, resolved[prompt])
                        self.cache_misses += 1
            finally:
                # Also run after tokenization, encoding, or publication errors.
                # Moving the encoder is inside try so a partial accelerator
                # transfer (e.g. OOM) does not strand some T5 layers there.
                if self.offload_encoder:
                    self._move_encoder("cpu")

        contexts = torch.stack([resolved[prompt][0] for prompt in prompts], dim=0)
        masks = torch.stack([resolved[prompt][1] for prompt in prompts], dim=0)
        # Match the established Wan training contract used by robot datasets:
        # padded context rows are zero, while cross-attention sees a dense mask.
        # stack already owns fresh batch storage; it does not alias LRU/shard
        # payloads, so a second full-batch clone is unnecessary.
        contexts[~masks] = 0
        if self.text_padding_visible:
            masks = torch.ones_like(masks, dtype=torch.bool)
        return contexts.to(self.device), masks.to(self.device)
