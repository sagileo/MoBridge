"""Spatial curriculum: native decoder pixels, fixed teacher grid, bounded masks."""
import copy
from types import SimpleNamespace

import pytest
import torch

import mobridge.models.long_sequence as ls
from mobridge.models.video_augmentation import augment_video_batch


def test_production_prefix_excludes_all_generation_tokens():
    model = SimpleNamespace(horizon=60, long_sequence_options={"highres_spatial_protocol": ls.HIGHRES_PROTOCOL})
    nr, ng = 30 * 52, 16 * 30 * 52
    model._build_mot_attention_mask = lambda *args: pytest.fail("full mask built")
    state = dict(latent=dict(latent_keep=torch.tensor([False, True])),
                 video=dict(meta=dict(reference_token_count=nr)), action={})
    out = ls.mot_mask_kwargs(model, state, dict(video=nr+ng, latent=120, action=120), "cpu")
    mask = out["native_prefix_attention_mask"]
    assert out["attention_mask"] is None and mask.shape == (2, 1800, 1800)
    assert mask.any(-1).all() and not mask[0, :, :120].any()


def test_compact_native_reuse_outputs_and_gradients_match_full_checkpointed():
    from test_mot_cross_reference_reuse import _fixture, _loss
    torch.manual_seed(12)
    fixture = _fixture(checkpoint=True, targets=(1, 1, 0))
    result = []
    for compact, (mot, base, cross, raw, _) in ((False, copy.deepcopy(fixture)), (True, fixture)):
        if compact:
            base.update(ls.mot_mask_kwargs(
                SimpleNamespace(horizon=2, long_sequence_options={"highres_spatial_protocol": ls.HIGHRES_PROTOCOL}),
                dict(latent=dict(latent_keep=torch.tensor([True, False])),
                     video=dict(meta=dict(reference_token_count=2)), action={}),
                {k:v.shape[1] for k,v in base["embeds_all"].items()}, "cpu"))
        outputs = mot(**base, cross_reference=cross)
        _loss(outputs).backward()
        grads = {k: p.grad for k, p in mot.named_parameters()}
        grads.update({k:v.grad for k,v in raw.items()})
        result.append((outputs, grads))
    for a,b in zip(result[0], result[1]):
        assert a.keys() == b.keys()
        for k in a:
            assert (a[k] is None) == (b[k] is None), k
            if a[k] is not None:
                torch.testing.assert_close(a[k], b[k], rtol=0, atol=0, msg=k)


def test_decoupled_encoder_and_decoder_highres_and_features_only(monkeypatch):
    # Small but unequal grids, using actual five-chunk indexing and batch path.
    from test_long_sequence_encoder import model, batch
    monkeypatch.setattr(ls, "ENCODER_HW", (32, 32))
    monkeypatch.setattr(ls, "DECODER_HW", (48, 80))
    m = model()
    m.long_sequence_options = m.cfg.disentangled_stage1["long_sequence"]
    m.long_sequence_options.update(highres_spatial_protocol=ls.HIGHRES_PROTOCOL)
    sample = batch()
    high = torch.arange(61, dtype=torch.uint8)[None, :, None, None, None].expand(2,-1,3,48,80)
    sample.update(decoder_obs=high[:,0], decoder_future_obs=high[:,1:])
    z, _, _, _ = ls.encode_chunked_teacher(m, sample, detach=False, mode="none")
    first, future = m.target_calls[0]
    torch.testing.assert_close(first, high[:,0].float()/127.5-1.)
    torch.testing.assert_close(future, high[:,1:].float()/127.5-1.)
    assert m.wan_vfm.seen[0].shape == (10,13,3,32,32)
    assert ls.inference_decoder_obs(m, sample) is sample["decoder_obs"]
    override = sample["decoder_obs"].clone()
    assert ls.inference_decoder_obs(m, sample, override) is override
    with pytest.raises(ValueError, match="decoder_obs"):
        ls.inference_decoder_obs(m, sample, sample["obs"])
    sample.pop("decoder_obs")
    sample.pop("decoder_future_obs")
    with pytest.raises(ValueError, match="VAE target"):
        ls.encode_chunked_teacher(m, sample, detach=True, mode="none")
    m._i2v_features_only = True
    actual, target, _, _ = ls.encode_chunked_teacher(m, sample, detach=True, mode="none")
    assert target is None and len(m.target_calls) == 1
    torch.testing.assert_close(z, actual, atol=0, rtol=0)


def test_inference_cache_normalizes_uint8_keeps_target_identity(monkeypatch):
    from test_long_sequence_model import long_model
    monkeypatch.setattr(ls, "DECODER_HW", (16, 32))
    m, _ = long_model()
    m.long_sequence_options["highres_spatial_protocol"] = ls.HIGHRES_PROTOCOL
    m.eval()
    obs = torch.full((1, 3, 16, 32), 255, dtype=torch.uint8)
    seen = []
    original = m.wan_vae.prepare_i2v_condition
    def spy(pixels, frames):
        seen.append(pixels)
        return original(pixels, frames)
    monkeypatch.setattr(m.wan_vae, "prepare_i2v_condition", spy)
    image = m.prepare_inference_image_condition(obs)
    first = m._encode_inference_first_frame(obs, image_condition=image)
    assert image["image"] is obs and first.shape[2] == 1 and len(seen) == 1
    torch.testing.assert_close(seen[0], torch.ones_like(seen[0]))
    with pytest.raises(ValueError, match="another"):
        m._encode_inference_first_frame(obs.clone(), image_condition=image)


def test_training_and_inference_oracle_need_no_decoder_future_for_generation(monkeypatch):
    from test_long_sequence_model import long_model
    monkeypatch.setattr(ls, "ENCODER_HW", (32, 32))
    monkeypatch.setattr(ls, "DECODER_HW", (32, 48))
    model, sample = long_model(checkpoint=True)
    model.long_sequence_options["highres_spatial_protocol"] = ls.HIGHRES_PROTOCOL
    sample["decoder_obs"] = torch.randn(5, 3, 32, 48)
    sample["decoder_future_obs"] = torch.randn(5, 60, 3, 32, 48)
    model.train()
    model._build_mot_attention_mask = lambda *args: pytest.fail("allocated full G mask")
    loss = model(sample)
    assert torch.isfinite(loss["loss"]) and "cross_pair/loss_action" in loss
    loss["loss"].backward()
    assert model.compressor.query_tokens.grad.abs().sum() > 0
    model.eval()
    del sample["decoder_future_obs"]
    image = model.prepare_inference_image_condition(sample["decoder_obs"])
    out = model.infer_eval_batch(sample, num_inference_steps=1, image_condition=image)
    assert out["video_latents"].shape[2] == 16
    # Re-inject exactly the three native test draws; model seed no longer determines them.
    g = torch.Generator().manual_seed(42)
    draws = {k: torch.randn(out[key].shape, generator=g)
             for k, key in (("video", "video_latents"), ("action", "action"), ("camera", "camera"))}
    replay = model.infer_eval_batch(sample, num_inference_steps=1, image_condition=image, seed=123,
                                    initial_noise=draws)
    for key in ("video_latents", "action", "camera"):
        torch.testing.assert_close(replay[key], out[key], rtol=0, atol=0)
    with pytest.raises(ValueError, match="initial camera noise"):
        model.infer_eval_batch(sample, num_inference_steps=1, image_condition=image,
                               initial_noise=dict(draws, camera=draws["camera"].half()))


def test_chunked_highres_jitter_matches_old_draw_and_pixels():
    x = torch.randn(2, 9, 3, 29, 50).clamp(-1,1)
    opts = dict(enabled=True, layout="single_view", decoder_view=dict(crop_prob=1., color_jitter_prob=1.))
    def run(chunk):
        torch.manual_seed(22)
        out = augment_video_batch(x, config=opts, view_name="decoder_view", frame_chunk_size=chunk)
        return out, torch.get_rng_state()
    ref, rng = run(0)
    out, chunk_rng = run(4)
    torch.testing.assert_close(ref, out, rtol=1e-5, atol=2e-6)
    assert torch.equal(rng, chunk_rng)
