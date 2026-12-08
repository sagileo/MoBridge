"""Lightweight CPU tests for MoBridge RGB inference routing and weights interchange."""
import numpy as np
import pytest
from PIL import Image
import torch

from mobridge import transfer
from mobridge.checkpoint import (
    COMPONENTS,
    FORMAT,
    MODEL,
    STAGE1,
    STAGE2,
    build_checkpoint_payload,
    load_weights,
    weights_payload,
)


def fake_clip(value):
    return transfer.Clip(np.full((61, 256, 320, 3), value, np.uint8), np.arange(61) / 30.0)


class FakeModel:
    class cfg:
        embodiment_source_ids = {"egodex": 0}

    def __init__(self):
        self.calls = []

    def extract_latent_groups(self, batch, **options):
        assert options["featuremask_mode"] == "none" and options["mask_seed"] == 42
        assert batch["obs"].shape == (1, 3, 256, 320) and batch["future_obs"].shape == (1, 60, 3, 256, 320)
        assert batch["image_is_pad"].shape == (1, 61) and not batch["image_is_pad"].any()
        self.calls.append("encode")
        number = len(self.calls)
        return {key: torch.full((1, 60, 32), value) for key, value in (("motion", number), ("camera", -number))}

    def prepare_inference_image_condition(self, image):
        assert image.dtype == torch.uint8 and image.shape == (1, 3, 480, 832)
        return {"reference": image}

    def infer_eval_batch(self, condition, **kwargs):
        self.condition, self.kwargs = condition, kwargs
        return {"video": [Image.new("RGB", (832, 480))] * 61}


@pytest.mark.parametrize("separate", [False, True])
def test_control_routing(separate):
    m = FakeModel()
    motion = fake_clip(10)
    draws = {"video": object(), "action": object(), "camera": object()}  # FakeModel checks routing only.
    output = transfer.generate(
        m,
        motion,
        fake_clip(30) if separate else None,
        Image.new("RGB", (123, 246)),
        {"context": None},
        source="egodex",
        seed=42,
        steps=7,
        guidance=(1.0, 1.5, 2.0),
        target_view="center_crop",
        initial_noise=draws,
    )
    groups = m.kwargs["latent_groups"]
    assert m.kwargs["initial_noise"] is draws
    assert len(output) == 61 and m.calls.count("encode") == (2 if separate else 1)
    assert (groups["motion"] == 1).all() and (groups["camera"] == (-2 if separate else -1)).all()
    assert m.kwargs["source_frame_times_sec"].shape == (1, 61)
    assert m.kwargs["source_frame_times_sec"][0, -1] == 2.0
    assert m.kwargs["motion_guidance_scale"] == 1.5 and m.kwargs["camera_guidance_scale"] == 2.0
    assert m.condition["proprio"] is None and m.condition["source"] == ["egodex"]
    assert m.condition["decoder_obs"] is m.kwargs["image_condition"]["reference"]


def test_static_camera_routing():
    m = FakeModel()
    motion = fake_clip(10)
    output = transfer.generate(
        m,
        motion,
        None,
        Image.new("RGB", (123, 246), color=(128, 64, 32)),
        {"context": None},
        source="egodex",
        seed=42,
        steps=7,
        guidance=(3.0, 3.0, 1.0),
        static_camera=True,
        initial_noise={"video": None, "action": None, "camera": None},
    )
    groups = m.kwargs["latent_groups"]
    assert len(output) == 61 and m.calls.count("encode") == 2
    assert (groups["motion"] == 1).all() and (groups["camera"] == -2).all()
    with pytest.raises(ValueError, match="static_camera"):
        transfer.generate(
            m,
            motion,
            fake_clip(30),
            Image.new("RGB", (123, 246)),
            {"context": None},
            source="egodex",
            seed=42,
            steps=7,
            guidance=(1.0, 1.0, 1.0),
            static_camera=True,
        )


@pytest.mark.parametrize("separate", [False, True])
def test_comparison_frames_layout(separate):
    motion = fake_clip(10)
    camera = fake_clip(30) if separate else None
    generated = [Image.new("RGB", (832, 480))] * 61
    comp = transfer.build_comparison_frames(generated, motion, camera)
    assert len(comp) == 61
    w, h = comp[0].size
    # 320x256 scaled to height 480 -> width 600; 2 panels = 600+4+832=1436, 3 panels = 600+4+600+4+832=2040.
    assert h == 480 + 32
    assert w == (2040 if separate else 1436)
    assert w % 2 == 0 and h % 2 == 0


def test_merge_video_lora_and_offload_vfm():
    from mobridge.models.wan22.lora import LoRALinear, VIDEO_LORA_TARGETS, inject_video_lora, merge_video_lora

    class DummyBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = torch.nn.Module()
            self.cross_attn = torch.nn.Module()
            for k in ("q", "k", "v", "o"):
                setattr(self.self_attn, k, torch.nn.Linear(8, 8))
                setattr(self.cross_attn, k, torch.nn.Linear(8, 8))
            self.cross_attn.k_img = torch.nn.Linear(8, 8)
            self.cross_attn.v_img = torch.nn.Linear(8, 8)
            self.ffn = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.GELU(), torch.nn.Linear(16, 8))

    class DummyVideoExpert(torch.nn.Module):
        has_image_input = True

        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([DummyBlock()])

    expert = DummyVideoExpert().eval()
    inject_video_lora(expert, rank=4, alpha=8.0, dropout=0.0)
    for m in expert.modules():
        if isinstance(m, LoRALinear):
            torch.nn.init.normal_(m.lora_B, std=0.1)
    x = torch.randn(2, 8)
    before = expert.blocks[0].self_attn.q(x).detach().clone()
    assert merge_video_lora(expert) == len(VIDEO_LORA_TARGETS)
    assert isinstance(expert.blocks[0].self_attn.q, torch.nn.Linear)
    after = expert.blocks[0].self_attn.q(x)
    assert torch.allclose(before, after, atol=1e-5)

    # offload_vfm_encoders clears _teacher/_encoder/_vae attributes
    class StubVFM:
        _teacher = object()
        _encoder = object()
        _vae = object()

    class StubModel:
        raev2 = {"v": StubVFM()}

    m = StubModel()
    transfer.offload_vfm_encoders(m)
    assert m.raev2["v"]._teacher is None and m.raev2["v"]._encoder is None and m.raev2["v"]._vae is None


def test_weights_interchange_and_stage_transfer(tmp_path, monkeypatch):
    import mobridge.checkpoint as ck

    class SharedTCPManoFMStage1Model:
        def __init__(self, stage):
            self.cfg = {"stage": stage}
            for comp in COMPONENTS:
                setattr(self, comp, torch.nn.Linear(2, 1))

    m1 = SharedTCPManoFMStage1Model(STAGE1)
    m2 = SharedTCPManoFMStage1Model(STAGE2)
    sig = {"test": "shared_arch"}
    monkeypatch.setattr(ck, "model_contract", lambda _: sig)
    monkeypatch.setattr(ck, "stage_name", lambda cfg: cfg["stage"])

    # Stage 1 -> Stage 2 warm-start loading works when require_stage is None.
    s1_path = tmp_path / "stage1.pt"
    payload1 = build_checkpoint_payload(m1, step=10000)
    assert set(payload1) == {"format", "class", "stage", "contract", "step", *COMPONENTS}
    assert payload1["format"] == FORMAT and payload1["stage"] == STAGE1
    torch.save(payload1, s1_path)
    assert load_weights(m2, s1_path) == 10000

    # Stage 2 inference rejects a Stage 1 checkpoint when require_stage=STAGE2.
    with pytest.raises(ValueError, match=STAGE2):
        load_weights(m2, s1_path, require_stage=STAGE2)

    # Stage 2 checkpoint passes strict Stage 2 inference requirement.
    s2_path = tmp_path / "stage2.pt"
    payload2 = build_checkpoint_payload(m2, step=5000)
    torch.save(payload2, s2_path)
    assert load_weights(m2, s2_path, require_stage=STAGE2) == 5000

    # Public weights need no training counter; re-export must not invent one.
    public = {k: v for k, v in payload2.items() if k != "step"}
    torch.save(public, s2_path)
    assert "step" not in weights_payload(s2_path)
    assert load_weights(m2, s2_path, require_stage=STAGE2) is None

    # Legacy component format still normalizes cleanly.
    legacy = tmp_path / "legacy.pt"
    torch.save(
        {
            "format": "mobridge_61x480_weights_v1",
            "class": MODEL,
            "contract": sig,
            "step": 2,
            **{k: getattr(m2, k).state_dict() for k in COMPONENTS},
        },
        legacy,
    )
    clean = weights_payload(legacy)
    assert clean["format"] == FORMAT and clean["stage"] == STAGE2 and clean["step"] == 2

    # Architecture and tensor mismatches are rejected.
    broken = dict(payload2, contract={"test": "other"})
    torch.save(broken, s2_path)
    with pytest.raises(ValueError, match="differ"):
        load_weights(m2, s2_path)
    broken = dict(payload2, mot={"bad": torch.ones(1)})
    torch.save(broken, s2_path)
    with pytest.raises(ValueError, match="keys/shapes"):
        load_weights(m2, s2_path)
