"""Exercise the actual Accelerate scheduler wrapper on CPU, without initializing distributed or a model."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

from accelerate.scheduler import AcceleratedScheduler
from omegaconf import open_dict
import pytest
import torch

from mobridge.training import trainer
from scripts.train import arguments, load_config


@pytest.mark.parametrize("world", [1, 16, 32])
def test_lr_counts_completed_updates_only(world, monkeypatch, tmp_path):
    cfg, _ = load_config(arguments(["--config", "configs/stage2_61x480.yaml",
                                   "--output-dir", str(tmp_path), "--check-config"]))
    # prepare_training_recipe normally binds the data receipt before constructing a trainer.
    # This clock-only test deliberately has no dataset or model.
    with open_dict(cfg):
        cfg.data_identity = {"protocol": "unified_manifest_sha256_v1"}

    class StopBeforeSetup(Exception):
        pass

    # Capture the real trainer configuration instead of hard-coding the correct flag in the test.
    accelerator_args = {}
    def capture(**kwargs):
        accelerator_args.update(kwargs)
        raise StopBeforeSetup
    monkeypatch.setattr(trainer, "Accelerator", capture)
    with pytest.raises(StopBeforeSetup):
        trainer.MoBridgeTrainer(cfg=cfg, model=None, train_dataset=None)
    assert accelerator_args["step_scheduler_with_optimizer"] is False
    monkeypatch.setattr("accelerate.scheduler.AcceleratorState", lambda: NS(num_processes=world))

    base = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(()))], lr=float(cfg.learning_rate))
    acc = NS(sync_gradients=False, optimizer_step_was_skipped=False)
    context = NS(cfg=cfg, lr_min=float(cfg.lr_min), max_steps=508, optimizer=base)
    schedule = trainer.MoBridgeTrainer._build_scheduler(context)
    wrapped = AcceleratedScheduler(schedule, base,
        step_with_optimizer=accelerator_args["step_scheduler_with_optimizer"], split_batches=False)
    # Like the prepared optimizer, under accumulation/overflow the adapter performs no update.
    step = lambda: base.step() if acc.sync_gradients and not acc.optimizer_step_was_skipped else None
    runtime = NS(optimizer=NS(step=step, zero_grad=Mock()), accelerator=acc, scheduler=wrapped)
    updates = 0
    for micro in range(4 * (508 + 1)):
        acc.sync_gradients = (micro + 1) % 4 == 0
        acc.optimizer_step_was_skipped = micro == 7
        prev = base.param_groups[0]["lr"]
        did_step = trainer.MoBridgeTrainer._step_optimizer(runtime)
        updates += int(did_step)
        assert schedule.last_epoch == updates
        if not did_step:
            assert base.param_groups[0]["lr"] == prev
        if updates == 500:
            assert base.param_groups[0]["lr"] == pytest.approx(float(cfg.learning_rate))
    assert updates == 508
    assert base.param_groups[0]["lr"] == pytest.approx(float(cfg.lr_min))
