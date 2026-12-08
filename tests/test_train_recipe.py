"""CPU tests for the two-stage MoBridge training configs, resume validation, and evaluation."""
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from mobridge.checkpoint import STAGE1, STAGE2, model_contract
from mobridge.evaluation import long_sequence as eval_mod
from mobridge.training.phase import manifest_identity, validate_and_bind_phase
from scripts.train import arguments, load_config

ROOT = Path(__file__).resolve().parents[1]
STAGE1_CFG = ROOT / "configs" / "stage1_13x256.yaml"
STAGE2_CFG = ROOT / "configs" / "stage2_61x480.yaml"


def test_stage1_and_stage2_configs_share_architecture(tmp_path):
    cfg1, stage1 = load_config(
        arguments(["--config", str(STAGE1_CFG), "--check-config", "--output-dir", str(tmp_path / "s1")])
    )
    cfg2, stage2 = load_config(
        arguments(["--config", str(STAGE2_CFG), "--check-config", "--output-dir", str(tmp_path / "s2")])
    )
    assert stage1 == STAGE1
    assert cfg1.max_steps == 10000
    assert cfg1.batch_size == 8 and cfg1.gradient_accumulation_steps == 4
    assert float(cfg1.learning_rate) == pytest.approx(1e-4)
    assert int(cfg1.model.action_horizon) == 12
    assert float(cfg1.model.stage1_text_dropout_prob) == 1.0
    assert not cfg1.video61_highres.enabled
    assert len(cfg1.data.source_sampling.weights) == 5

    assert stage2 == STAGE2
    assert cfg2.max_steps == 5000
    assert cfg2.batch_size == 1 and cfg2.gradient_accumulation_steps == 4
    assert float(cfg2.learning_rate) == pytest.approx(2e-5)
    assert int(cfg2.model.action_horizon) == 60
    assert float(cfg2.model.stage1_text_dropout_prob) == pytest.approx(0.1)
    assert cfg2.video61_highres.enabled
    assert cfg2.video61_highres.protocol == "dualview_832x480_v1"
    assert cfg2.video61_highres.cross_pair_mode == "external_motion_b_to_a_v1"
    assert cfg2.model.video_lora.rank == 32
    assert len(cfg2.data.source_sampling.weights) == 5

    # Stage 1 and Stage 2 share identical trainable model contract for direct weight transfer.
    assert model_contract(cfg1.model) == model_contract(cfg2.model)


def test_phase_refuses_incomplete_or_mismatched_resume_state(tmp_path):
    cfg, _ = load_config(arguments(["--config", str(STAGE2_CFG), "--output-dir", str(tmp_path)]))
    for key, filename in (("train_manifest", "train.jsonl"), ("val_manifest", "val.jsonl"), ("stats_path", "stats.json")):
        path = tmp_path / filename
        path.write_text("{}", encoding="utf-8")
        cfg.data[key] = str(path)
    world = 2
    validate_and_bind_phase(cfg, world)
    state = tmp_path / "checkpoints" / "state" / "step_000100"
    state.mkdir(parents=True)
    metadata = dict(
        global_step=100,
        world_size=world,
        batch_size=1,
        gradient_accumulation_steps=4,
        max_steps=5000,
        phase_fingerprint=cfg.phase_fingerprint,
        data_identity=manifest_identity(cfg.data),
        sample_order_fingerprint="test-receipt",
    )
    (state / "trainer_state.json").write_text(json.dumps(metadata), encoding="utf-8")
    cfg.resume = str(state)
    with pytest.raises(ValueError, match="Incomplete"):
        validate_and_bind_phase(cfg, world)

    for name in (
        "scheduler.bin",
        "random_states_0.pkl",
        "random_states_1.pkl",
        "0_model_states.pt",
        "0_optim_states.pt",
        "1_optim_states.pt",
    ):
        (state / name).write_bytes(b"test")
    # A resolved saved config also contains these derived/warm-start fields.
    cfg.init_weights = "weights/old-stage.pt"
    cfg.data_identity = metadata["data_identity"]
    cfg.model.disentangled_stage1.reference_cross_pair.data_contract = {"runtime": "rebuilt"}
    validate_and_bind_phase(cfg, world)
    assert cfg.phase_fingerprint == metadata["phase_fingerprint"]

    (state / "trainer_state.json").write_text(json.dumps({k: v for k, v in metadata.items()
                                                          if k != "data_identity"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Legacy state.*init-weights"):
        validate_and_bind_phase(cfg, world)
    (state / "trainer_state.json").write_text(json.dumps(metadata), encoding="utf-8")
    val = Path(cfg.data.val_manifest)
    val.write_text("changed records with same path")
    with pytest.raises(ValueError, match="val_manifest"):
        validate_and_bind_phase(cfg, world)
    val.write_text("{}", encoding="utf-8")

    cfg.max_steps += 1
    with pytest.raises(ValueError, match="match"):
        validate_and_bind_phase(cfg, world)


def test_invalid_stage_pairing_rejected(tmp_path):
    cfg2, _ = load_config(arguments(["--config", str(STAGE2_CFG), "--output-dir", str(tmp_path / "s2")]))
    cfg2.gradient_accumulation_steps = 1
    with pytest.raises(ValueError, match="gradient_accumulation_steps=4"):
        validate_and_bind_phase(cfg2, 1)

    cfg1, _ = load_config(arguments(["--config", str(STAGE1_CFG), "--output-dir", str(tmp_path / "s1")]))
    cfg1.batch_size = 1
    with pytest.raises(ValueError, match="batch_size >= 2"):
        validate_and_bind_phase(cfg1, 1)

    cfg1.batch_size = 8
    cfg1.model.stage1_text_dropout_prob = 0.1
    with pytest.raises(ValueError, match="without captions"):
        validate_and_bind_phase(cfg1, 1)


@pytest.mark.parametrize("config_path,horizon,frames,expected_key", [
    (STAGE1_CFG, 12, 13, "agibot/self13_textcfg1"),
    (STAGE2_CFG, 60, 61, "agibot/self61_textcfg1"),
])
def test_eval_route_for_both_stages(tmp_path, monkeypatch, config_path, horizon, frames, expected_key):
    cfg, _ = load_config(arguments(["--config", str(config_path), "--output-dir", str(tmp_path)]))
    cfg.eval_samples_per_source = 1

    class Example:
        normalizers = {"agibot": {}}

        def __len__(self):
            return 3

        def __getitem__(self, index):
            return dict(
                source="agibot",
                decoder_spatial_mode="resize",
                frame_times_sec=torch.arange(frames, dtype=torch.float32),
                obs=torch.zeros(1),
                decoder_obs=torch.zeros(1),
                context=torch.zeros(1, 1, 2),
                empty_context=torch.zeros(1, 1, 2),
                empty_context_mask=torch.ones(1, 1),
            )

    trainer = NS(
        cfg=cfg,
        accelerator=NS(process_index=0, num_processes=1, is_main_process=True, autocast=nullcontext),
        val_dataset=NS(sources={"agibot": Example()}),
        global_step=10,
        output_dir=tmp_path,
        _resolve_text_context=lambda x: x,
        _collate_eval_samples=lambda x: x[0],
        eval_num_inference_steps=10,
    )
    model = NS(
        cfg=cfg.model,
        training=False,
        horizon=horizon,
        featuremask_options={"mode": "dual"},
        extract_latent_groups=lambda *a, **kw: {},
        prepare_inference_image_condition=lambda x: None,
    )
    calls = []

    def predict(mdl, batch, normalizers, **kw):
        calls.append((mdl.horizon, kw["text_cfg"], kw["seed"], len(kw["source_frame_times_sec"])))
        return {"video_psnr": 20.0}

    monkeypatch.setattr(eval_mod, "evaluate_sample", predict)
    result = eval_mod.evaluate_training(trainer, model)
    assert json.loads((tmp_path / "eval/step_000010_metrics.json").read_text())["global_step"] == 10
    assert calls == [(horizon, 1.0, 42, frames)]
    assert set(result["sources"]) == {expected_key}
