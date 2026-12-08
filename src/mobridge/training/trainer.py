"""Clean Accelerate + DeepSpeed ZeRO-1 trainer for MoBridge Stage 1 & Stage 2."""
from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
from typing import Any

from accelerate import Accelerator
from omegaconf import OmegaConf, open_dict
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from mobridge.checkpoint import STAGE2, load_weights
from mobridge.data.cross_pair import (
    CrossPairCollator,
    ExternalCrossCollator,
    ExternalCrossDataset,
    ExternalCrossSampler,
    build_cross_pair_protocol,
)
from mobridge.data.dataset import MoBridgeMixtureDataset, ValidationSources, build_datasets
from mobridge.data.sampling import ManifestSampler, save_or_load_order
from mobridge.evaluation.long_sequence import evaluate_training
from mobridge.models.world_latent_mot import WorldLatentMoTConfig, build_mobridge_model
from mobridge.training.collate import collate_batch, restore_uint8_video_batch
from mobridge.training.experiment_tracking import swanlab_options, swanlab_resume_id, tracking_selection
from mobridge.training.online_text_cache import OnlineTextEmbeddingCache
from mobridge.training.phase import EXTERNAL_MOTION, manifest_identity, require_resume_identity, validate_and_bind_phase
from mobridge.training.runtime import (
    _capture_resume_source_topology,
    _mixed_precision_to_model_dtype,
    _normalize_mixed_precision,
    _resolve_train_device,
    _save_run_config_atomically,
    misc,
    set_global_seed,
    setup_logging,
)
from mobridge.training.schedule_config import extra_eval_steps, extra_save_eval_steps, resolve_warmup_steps
from mobridge.utils.wan21_assets import inspect_wan21_assets

logger = logging.getLogger(__name__)

_CONSOLE_LOSS_KEYS = (
    "loss_video",
    "loss_camera",
    "loss_tcp",
    "loss_mano",
    "cross_pair/loss_action",
    "cross_pair/loss_mano",
)


def _trainable_parameters(model) -> list[torch.nn.Parameter]:
    params: list[torch.nn.Parameter] = []
    seen: set[int] = set()
    for p in model.dit.parameters():
        if p.requires_grad and id(p) not in seen:
            seen.add(id(p))
            params.append(p)
    proprio = getattr(model, "proprio_encoder", None)
    if proprio is not None:
        for p in proprio.parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                params.append(p)
    return params


class MoBridgeTrainer:
    """Two-stage MoBridge trainer (Stage 1: 13f 256p, Stage 2: 61f 480p)."""

    def __init__(
        self,
        *,
        cfg,
        model,
        train_dataset: MoBridgeMixtureDataset,
        val_dataset: ValidationSources | None = None,
    ):
        self.cfg = cfg
        self.model = model
        self.train_dataset = train_dataset
        self.data_identity = OmegaConf.to_container(cfg.data_identity, resolve=True)
        self.val_dataset = val_dataset
        self.output_dir = Path(cfg.output_dir)
        self.seed = int(cfg.seed)
        self.batch_size = int(cfg.batch_size)
        self.gradient_accumulation_steps = int(cfg.gradient_accumulation_steps)
        self.max_steps = int(cfg.max_steps)
        self.learning_rate = float(cfg.learning_rate)
        self.lr_min = float(cfg.get("lr_min", 1e-6))
        self.weight_decay = float(cfg.weight_decay)
        self.max_grad_norm = float(cfg.max_grad_norm)
        self.log_every = int(cfg.log_every)
        self.save_every = int(cfg.save_every)
        self.eval_every = int(cfg.eval_every)
        self.eval_at_end = bool(cfg.get("eval_at_end", True))
        self.eval_num_inference_steps = int(cfg.eval_num_inference_steps)
        self.extra_save_eval = extra_save_eval_steps(cfg)
        self.extra_eval = extra_eval_steps(cfg)
        self.resume = cfg.get("resume")

        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            mixed_precision=_normalize_mixed_precision(str(cfg.mixed_precision)),
            # Our warmup/cosine horizon counts optimizer updates, not per-rank batches.
            step_scheduler_with_optimizer=False,
        )
        self.global_step = 0
        self.epoch = 0
        self.batch_in_epoch = 0
        self._tracker = None
        self._tracker_run_id: str | None = None

        text_cfg = dict(OmegaConf.to_container(cfg.data.online_text_embedding_cache, resolve=True))
        text_cfg.setdefault("read_workers", 4)
        self.text_cache = OnlineTextEmbeddingCache(text_cfg, device=self.accelerator.device)
        self._empty_text_only = float(cfg.model.get("stage1_text_dropout_prob", 0.0)) == 1.0

        self.optimizer = AdamW(
            _trainable_parameters(self.model),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        self.scheduler = self._build_scheduler()
        self.train_loader, self.train_sampler = self._build_loader()
        self.model, self.optimizer, self.train_loader, self.scheduler = self.accelerator.prepare(
            self.model, self.optimizer, self.train_loader, self.scheduler
        )
        self._init_tracking()

    def _build_scheduler(self):
        warmup = resolve_warmup_steps(self.cfg, self.max_steps)
        cosine_steps = max(1, self.max_steps - warmup)
        cosine = CosineAnnealingLR(self.optimizer, T_max=cosine_steps, eta_min=self.lr_min)
        if warmup == 0:
            return cosine
        linear = LinearLR(self.optimizer, start_factor=1.0 / max(1, warmup), end_factor=1.0, total_iters=warmup)
        return SequentialLR(self.optimizer, schedulers=[linear, cosine], milestones=[warmup])

    def _step_optimizer(self) -> bool:
        self.optimizer.step()
        updated = self.accelerator.sync_gradients and not self.accelerator.optimizer_step_was_skipped
        if updated:
            self.scheduler.step()
        self.optimizer.zero_grad()
        return updated

    def _build_loader(self):
        world = int(self.accelerator.num_processes)
        global_batch = world * self.batch_size * self.gradient_accumulation_steps
        sample_budget = self.max_steps * global_batch
        weights = dict(OmegaConf.to_container(self.cfg.data.source_sampling.weights, resolve=True))
        order_path = self.output_dir / f"sample_order_seed{self.seed}.npy"

        if self.accelerator.is_main_process:
            _, contract = save_or_load_order(
                self.train_dataset,
                order_path,
                weights,
                seed=self.seed,
                sample_budget=sample_budget,
                data_identity=self.data_identity,
            )
            logger.info(
                "[sampler] budget=%d samples (%d optimizer steps x global_batch=%d), counts=%s",
                contract["sample_budget"],
                self.max_steps,
                global_batch,
                contract["sample_counts"],
            )
        self.accelerator.wait_for_everyone()

        order_receipt = json.loads(order_path.with_suffix(".json").read_text(encoding="utf-8"))
        if order_receipt["data_identity"] != self.data_identity:
            raise ValueError("Local train/val/stats identity differs from the shared sample-order receipt")
        self.sample_order_fingerprint = order_receipt["fingerprint"]
        reuse = self.cfg.model.disentangled_stage1.get("reference_cross_pair") or {}
        cross_enabled = bool(reuse.get("enabled", False))
        external_b_to_a = (self.cfg.get("video61_highres") or {}).get("cross_pair_mode") == EXTERNAL_MOTION

        protocol = None
        if cross_enabled:
            protocol = getattr(self.train_dataset, "cross_pair_protocol", None)
            if protocol is None:
                raise RuntimeError("Missing bound cross_pair_protocol on training dataset")

        if external_b_to_a:
            if not cross_enabled:
                raise ValueError("External B->A mode requires reference_cross_pair.enabled=true")
            sampler = ExternalCrossSampler(
                self.train_dataset,
                order_path=order_path,
                batch_size=self.batch_size,
                num_processes=world,
                accumulation=self.gradient_accumulation_steps,
            )
            dataset = ExternalCrossDataset(self.train_dataset)
            collator = ExternalCrossCollator(collate_batch, protocol, seed=self.seed)
        else:
            sampler = ManifestSampler(
                self.train_dataset,
                order_path=order_path,
                batch_size=self.batch_size,
                num_processes=world,
                accumulation=self.gradient_accumulation_steps,
            )
            dataset = self.train_dataset
            collator = CrossPairCollator(collate_batch, protocol, seed=self.seed) if cross_enabled else collate_batch

        num_workers = int(self.cfg.get("num_workers", 2))
        loader_kwargs: dict[str, Any] = {
            "num_workers": num_workers,
            "pin_memory": bool(self.cfg.get("dataloader_pin_memory", True)),
        }
        if num_workers > 0:
            loader_kwargs["prefetch_factor"] = int(self.cfg.get("dataloader_prefetch_factor", 1))
            mp_ctx = self.cfg.get("dataloader_multiprocessing_context")
            if mp_ctx:
                loader_kwargs["multiprocessing_context"] = str(mp_ctx)

        generator = torch.Generator().manual_seed(self.seed + int(self.accelerator.process_index))
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            sampler=sampler,
            collate_fn=collator,
            generator=generator,
            **loader_kwargs,
        )
        return loader, sampler

    def _init_tracking(self) -> None:
        backend, enabled = tracking_selection(self.cfg)
        if not enabled or not self.accelerator.is_main_process:
            return
        if backend == "swanlab":
            import swanlab
            opts = swanlab_options(self.cfg, self.output_dir)
            run_id = swanlab_resume_id(self.cfg, self.resume)
            if run_id:
                opts["id"] = run_id
                opts["resume"] = "allow"
            run = swanlab.init(**opts)
            self._tracker = ("swanlab", swanlab)
            self._tracker_run_id = getattr(run, "id", run_id)
        elif backend == "wandb":
            import wandb
            wcfg = self.cfg.get("wandb") or {}
            run = wandb.init(
                project=wcfg.get("project", "mobridge"),
                name=wcfg.get("name", self.output_dir.name),
                mode=wcfg.get("mode", "online"),
            )
            self._tracker = ("wandb", wandb)
            self._tracker_run_id = getattr(run, "id", None)

    def _log_metrics(self, payload: dict[str, float], step: int) -> None:
        if not self.accelerator.is_main_process or self._tracker is None:
            return
        _, lib = self._tracker
        lib.log(payload, step=step)

    def _finish_tracking(self) -> None:
        if not self.accelerator.is_main_process or self._tracker is None:
            return
        _, lib = self._tracker
        lib.finish()

    def _collate_eval_samples(self, samples: list[dict]) -> dict:
        return collate_batch(samples)

    def _resolve_text_context(self, batch: dict) -> dict:
        batch = restore_uint8_video_batch(batch, device=self.accelerator.device)
        if "motion_donor" in batch and isinstance(batch["motion_donor"], dict):
            batch["motion_donor"] = restore_uint8_video_batch(batch["motion_donor"], device=self.accelerator.device)
        if not self.text_cache.enabled:
            raise ValueError("online_text_embedding_cache must be enabled for T5 text conditioning")
        batch = dict(batch)
        if self._empty_text_only:
            size = batch["obs"].shape[0]
            empty, mask = self.text_cache.resolve([""], allow_empty=True)
            batch["context"] = empty.expand(size, -1, -1)
            batch["context_mask"] = mask.expand(size, -1)
            batch["empty_context"], batch["empty_context_mask"] = empty, mask
            return batch
        batch["context"], batch["context_mask"] = self.text_cache.resolve(batch["prompt"])
        batch["empty_context"], batch["empty_context_mask"] = self.text_cache.resolve([""], allow_empty=True)
        return batch

    def save_checkpoint(self, step: int) -> None:
        self.accelerator.wait_for_everyone()
        unwrapped = self.accelerator.unwrap_model(self.model)
        weights_dir = self.output_dir / "checkpoints" / "weights"
        state_dir = self.output_dir / "checkpoints" / "state" / f"step_{step:06d}"
        if self.accelerator.is_main_process:
            weights_dir.mkdir(parents=True, exist_ok=True)
            unwrapped.save_checkpoint(weights_dir / f"step_{step:06d}.pt", step=step)
        if bool(self.cfg.get("save_full_states_for_resume", True)):
            state_dir.mkdir(parents=True, exist_ok=True)
            self.accelerator.save_state(str(state_dir))
            if self.accelerator.is_main_process:
                state_meta = {
                    "global_step": int(step),
                    "epoch": int(self.epoch),
                    "batch_in_epoch": int(self.batch_in_epoch),
                    "world_size": int(self.accelerator.num_processes),
                    "batch_size": self.batch_size,
                    "gradient_accumulation_steps": self.gradient_accumulation_steps,
                    "max_steps": self.max_steps,
                    "phase_fingerprint": self.cfg.get("phase_fingerprint"),
                    "data_identity": self.data_identity,
                    "sample_order_fingerprint": self.sample_order_fingerprint,
                    "swanlab_run_id": self._tracker_run_id,
                }
                (state_dir / "trainer_state.json").write_text(json.dumps(state_meta, indent=2), encoding="utf-8")
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            logger.info("[checkpoint] saved weights and state at step %d", step)

    def load_state(self, state_dir: str | Path) -> None:
        state_path = Path(state_dir)
        saved = json.loads((state_path / "trainer_state.json").read_text(encoding="utf-8"))
        require_resume_identity(saved, self.data_identity, self.sample_order_fingerprint)
        self.accelerator.load_state(str(state_path))
        self.global_step = int(saved["global_step"])
        self.epoch = int(saved.get("epoch", 0))
        self.batch_in_epoch = int(saved.get("batch_in_epoch", 0))
        self.train_sampler.set_epoch(self.epoch)
        self.train_sampler.set_resume_offset(self.batch_in_epoch)
        if self.accelerator.is_main_process:
            logger.info("[resume] restored full state from %s (step=%d, batch_offset=%d)",
                        state_path, self.global_step, self.batch_in_epoch)

    def evaluate(self) -> dict:
        self.accelerator.wait_for_everyone()
        unwrapped = self.accelerator.unwrap_model(self.model)
        unwrapped.eval()
        try:
            result = evaluate_training(self, unwrapped)
        finally:
            unwrapped.train()
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process and result.get("sources"):
            flat = {
                f"eval/{k}/{mk}": mv
                for k, metrics in result["sources"].items()
                for mk, mv in metrics.items()
                if isinstance(mv, (int, float)) and math.isfinite(mv)
            }
            logger.info("[eval step=%d] %s", self.global_step, json.dumps(result["sources"]))
            self._log_metrics(flat, self.global_step)
        return result

    def _reduce_metrics(self, loss: torch.Tensor, loss_dict: dict[str, torch.Tensor]) -> dict[str, float]:
        keys = [k for k in _CONSOLE_LOSS_KEYS if k in loss_dict]
        vals = [loss.detach().float().reshape(())] + [loss_dict[k].detach().float().reshape(()) for k in keys]
        packed = torch.stack(vals)
        reduced = self.accelerator.reduce(packed, reduction="mean")
        out = {"loss": float(reduced[0].item())}
        for idx, key in enumerate(keys, 1):
            out[key] = float(reduced[idx].item())
        return out

    def train(self) -> None:
        try:
            if self.resume:
                self.load_state(self.resume)
            self.model.train()
            unwrapped = self.accelerator.unwrap_model(self.model)

            while self.global_step < self.max_steps:
                # Accelerate calls set_epoch(iteration) when its iterator opens.
                # Keep that epoch in sync as well so a restored cursor is not reset.
                if hasattr(self.train_loader, "set_epoch"):
                    self.train_loader.set_epoch(self.epoch)
                self.train_sampler.set_epoch(self.epoch)
                for raw_batch in self.train_loader:
                    if self.global_step >= self.max_steps:
                        break
                    batch = self._resolve_text_context(raw_batch)
                    with self.accelerator.accumulate(self.model):
                        with self.accelerator.autocast():
                            loss, loss_dict = unwrapped.training_loss(batch)
                        self.accelerator.backward(loss)
                        grad_norm = None
                        if self.accelerator.sync_gradients:
                            grad_norm = self.accelerator.clip_grad_norm_(
                                _trainable_parameters(unwrapped), self.max_grad_norm
                            )
                        updated = self._step_optimizer()

                    self.batch_in_epoch += 1
                    # The cursor counts consumed data, including an overflow; the LR,
                    # checkpoint/eval cadence, and update budget count successful updates.
                    if not updated:
                        continue

                    self.global_step += 1
                    step = self.global_step
                    if step % self.log_every == 0 or step == 1 or step == self.max_steps:
                        metrics = self._reduce_metrics(loss, loss_dict)
                        metrics["lr"] = float(self.optimizer.param_groups[0]["lr"])
                        if grad_norm is not None:
                            metrics["grad_norm"] = float(grad_norm)
                        if self.accelerator.is_main_process:
                            parts = " ".join(f"{k}={v:.4g}" for k, v in metrics.items())
                            logger.info("step %d/%d | %s", step, self.max_steps, parts)
                            self._log_metrics(metrics, step)

                    should_save = (self.save_every > 0 and step % self.save_every == 0) or step in self.extra_save_eval
                    should_eval = (
                        (self.eval_every > 0 and step % self.eval_every == 0)
                        or step in self.extra_save_eval
                        or step in self.extra_eval
                    )
                    if should_save:
                        self.save_checkpoint(step)
                    if should_eval:
                        self.evaluate()

                self.epoch += 1
                self.batch_in_epoch = 0

            if self.save_every > 0 and self.global_step % self.save_every != 0:
                self.save_checkpoint(self.global_step)
            if self.eval_at_end and (self.eval_every <= 0 or self.global_step % self.eval_every != 0):
                self.evaluate()
        finally:
            self.text_cache.close()
            self._finish_tracking()


def prepare_training_recipe(cfg) -> tuple[MoBridgeMixtureDataset, ValidationSources, str]:
    """Validate config, build datasets, and bind runtime cross-pair protocol."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    identity = manifest_identity(cfg.data)
    stage = validate_and_bind_phase(cfg, world, data_identity=identity)
    with open_dict(cfg):
        cfg.data_identity = identity
    train_ds, val_ds = build_datasets(cfg)

    reuse = cfg.model.disentangled_stage1.get("reference_cross_pair") or {}
    if reuse.get("enabled", False):
        hybrid_opts = (
            OmegaConf.to_container(reuse.get("hybrid_options"), resolve=True)
            if reuse.get("protocol") == "shared_tcp_mano_hybrid_reference_cross_v1"
            else None
        )
        protocol = build_cross_pair_protocol(
            train_ds,
            pair_fraction=float(reuse.get("pair_fraction", 0.25)),
            hybrid_options=hybrid_opts,
            mano_model_dir=cfg.data.get("mano_model_dir"),
            mano_smplx_package=cfg.data.get("mano_smplx_package"),
        )
        train_ds.cross_pair_protocol = protocol
        with open_dict(cfg.model.disentangled_stage1.reference_cross_pair):
            cfg.model.disentangled_stage1.reference_cross_pair.data_contract = protocol
    return train_ds, val_ds, stage


def run_training(cfg) -> None:
    OmegaConf.resolve(cfg)
    if cfg.resume and not Path(str(cfg.resume)).exists():
        raise FileNotFoundError(f"Resume state directory not found: {cfg.resume}")
    _capture_resume_source_topology(cfg)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    expected_world = int(os.environ.get("MOBRIDGE_EXPECTED_WORLD_SIZE", str(world)))
    if world != expected_world:
        raise ValueError(f"WORLD_SIZE={world} differs from MOBRIDGE_EXPECTED_WORLD_SIZE={expected_world}")

    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    setup_logging(
        log_level=logging.INFO,
        is_main_process=int(os.environ.get("RANK", "0")) == 0,
        log_file=str(output / "train.log"),
    )
    misc.register_work_dir(str(output))
    set_global_seed(int(cfg.seed))

    inspect_wan21_assets(cfg.model.wan21_i2v.checkpoint_dir)
    train_ds, val_ds, stage = prepare_training_recipe(cfg)

    dtype = _mixed_precision_to_model_dtype(_normalize_mixed_precision(str(cfg.mixed_precision)))
    payload = OmegaConf.to_container(cfg.model, resolve=True)
    model_cfg = WorldLatentMoTConfig(
        **{k: v for k, v in payload.items() if k in WorldLatentMoTConfig.__dataclass_fields__}
    )
    model_cfg.fastwam_initialization.update(
        device=_resolve_train_device(),
        torch_dtype=str(dtype).replace("torch.", ""),
    )
    model = build_mobridge_model(model_cfg)

    if cfg.get("init_weights"):
        load_weights(model, cfg.init_weights)
        logger.info("Initialized weights from %s (fresh optimizer and LR schedule)", cfg.init_weights)

    global_batch = world * int(cfg.batch_size) * int(cfg.gradient_accumulation_steps)
    logger.info(
        "[%s] windows=%d global_batch=%d max_steps=%d lr=%g text_dropout=%g",
        stage,
        len(train_ds),
        global_batch,
        int(cfg.max_steps),
        float(cfg.learning_rate),
        float(cfg.model.stage1_text_dropout_prob),
    )

    trainer = MoBridgeTrainer(cfg=cfg, model=model, train_dataset=train_ds, val_dataset=val_ds)
    trainer.accelerator.wait_for_everyone()
    _save_run_config_atomically(cfg, output)
    trainer.train()
