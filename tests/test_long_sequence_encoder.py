from types import SimpleNamespace

import pytest
import torch

from mobridge.models.long_sequence import (
    assemble_latents, chunk_frames, chunk_mask_diagnostics,
    encode_chunked_teacher, local_video_latent_mask, long_sequence_config,
)


def config(chunks=5):
    return SimpleNamespace(action_horizon=12 * chunks, video_sample_stride=1,
        vae_temporal_downsample_factor=4, disentangled_stage1={"sink_tokens": 0,
        "long_sequence": dict(enabled=True, protocol="chunk13_joint61_v1",
            encoder_chunk_horizon=12, num_encoder_chunks=chunks,
            generation_horizon=12 * chunks, encoder_batch_chunk_size=0)})


class Codec:
    def __init__(self):
        self.seen = []

    def encode_targets(self, obs, future):
        video = torch.cat((obs[:, None], future), 1)
        self.seen.append(video.clone())
        result = video[:, ::4, :, ::8, ::8].transpose(1, 2)
        return result, result


class Compressor(torch.nn.Module):
    feature_order = ("wan2_2_vae",)

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(()))

    def forward(self, _, __, count, transitions, *, feature_sources,
                motion_feature_sources=None, camera_feature_sources=None):
        assert count == 12 and transitions == 3
        raw = feature_sources["wan2_2_vae"].mean((1, 3, 4))
        values = raw[:, 1:].repeat_interleave(4, 1)
        return torch.cat((values, values + 100), 1)[..., None] * self.scale


def model(chunks=5):
    result = SimpleNamespace(cfg=config(chunks), device="cpu", training=False,
        stage1_video_augmentation={}, wan_vfm=Codec(), raev2={},
        compressor=Compressor(), target_calls=[], _i2v_features_only=False)
    def target(obs, future):
        result.target_calls.append((obs.clone(), future.clone()))
        return torch.cat((obs[:, None], future), 1)[:, ::4].transpose(1, 2)
    result._prepare_video_target_and_image_condition = target
    return result


def batch(frames=61):
    video = torch.arange(frames).float()[None, :, None, None, None].expand(2, -1, 3, 32, 32)
    return dict(obs=video[:, 0], future_obs=video[:, 1:])


def test_chunk_boundaries_and_latent_group_order():
    frames = torch.arange(61).view(1, 61, 1)
    chunks = chunk_frames(frames)
    assert chunks[:, 0, 0].tolist() == [0, 12, 24, 36, 48]
    assert chunks[:, -1, 0].tolist() == [12, 24, 36, 48, 60]
    z = torch.cat((torch.arange(5)[:, None].expand(5, 12),
                   100 + torch.arange(5)[:, None].expand(5, 12)), 1)[..., None]
    result = assemble_latents(z, 1, 5)
    assert result.shape == (1, 120, 1)
    assert result[0, ::12, 0].tolist() == [0, 1, 2, 3, 4, 100, 101, 102, 103, 104]


def test_batched_encoder_single_continuous_target_and_gradient():
    m = model()
    z, target, count, transitions = encode_chunked_teacher(m, batch(), detach=False, mode="none")
    assert len(m.wan_vfm.seen) == 1 and m.wan_vfm.seen[0].shape[:2] == (10, 13)
    assert len(m.target_calls) == 1 and m.target_calls[0][1].shape[1] == 60
    assert target.shape[2] == 16 and (count, transitions) == (60, 15)
    assert z.shape == (2, 120, 1)
    z.sum().backward()
    assert m.compressor.scale.grad.abs() > 0


def test_chunk_limit_preserves_values_and_feature_only_skips_target():
    base = model()
    expected = encode_chunked_teacher(base, batch(), detach=True, mode="none")[0]
    limited = model()
    limited.cfg.disentangled_stage1["long_sequence"]["encoder_batch_chunk_size"] = 3
    limited._i2v_features_only = True
    actual, target, _, _ = encode_chunked_teacher(limited, batch(), detach=True, mode="none")
    torch.testing.assert_close(actual, expected)
    assert [len(item) for item in limited.wan_vfm.seen] == [3, 3, 3, 1]
    assert target is None and not limited.target_calls


def test_single_chunk_retains_original_query_protocol():
    m = model(1)
    z, target, count, transitions = encode_chunked_teacher(m, batch(13), detach=False, mode="none")
    assert z.shape == (2, 24, 1) and target.shape[2] == 4
    assert (count, transitions) == (12, 3)
    assert set(m.compressor.state_dict()) == {"scale"}


def test_color_augmentation_draw_is_whole_window(monkeypatch):
    from mobridge.models import video_augmentation
    calls = []
    def augment(obs, future, *, config):
        calls.append(future.shape)
        return obs + 1, future + 1, obs + 2, future + 2
    monkeypatch.setattr(video_augmentation, "make_stage1_dual_views", augment)
    m = model()
    m.training = True
    m.stage1_video_augmentation = {"enabled": True}
    encode_chunked_teacher(m, batch(), detach=False, mode="none")
    assert len(calls) == 1 and calls[0][1] == 60
    assert m.wan_vfm.seen[0][0, 0, 0, 0, 0] == 1
    assert m.target_calls[0][0][0, 0, 0, 0] == 2


def test_mask_random_pattern_shared_across_chunks_and_source_unmodified():
    from mobridge.models.dual_featuremask import sample_dual_pixel_masks, mask_dual_feature_sources
    body = torch.zeros(2, 61, 32, 32, dtype=torch.bool)
    body[:, :, 12:20, 12:20] = True
    centers = torch.full((2, 61, 2, 2), 16.)
    diagnostics = sample_dual_pixel_masks(body, body, centers,
        torch.ones(2, 61, 2, dtype=torch.bool), seed=42)
    split = chunk_mask_diagnostics(diagnostics)
    assert split["motion"]["body"].shape[:2] == (10, 13)
    patterns = split["motion"]["block_pattern"].reshape(2, 5, 2, 2)
    assert torch.equal(patterns, patterns[:, :1].expand_as(patterns))
    feature = torch.randn(10, 3, 4, 4, 4)
    before = feature.clone()
    motion, camera = mask_dual_feature_sources({"wan2_2_vae": feature}, split)
    torch.testing.assert_close(feature, before, rtol=0, atol=0)
    assert motion["wan2_2_vae"].shape == camera["wan2_2_vae"].shape == feature.shape
    assert diagnostics["motion"]["body"].shape[1] == 61


def test_local_direct_ca_only_and_global_same_group_self_attention():
    mask = local_video_latent_mask(video_tokens=34, reference_tokens=2,
                                  tokens_per_frame=2, horizon=60)
    assert not mask[:4].any()
    for plane in range(1, 16):
        chunk = (plane - 1) // 3
        expected = list(range(chunk * 12, (chunk + 1) * 12))
        expected += [i + 60 for i in expected]
        assert mask[2 + plane * 2].nonzero().flatten().tolist() == expected
    from mobridge.models.wan21_disentangled import build_wan21_disentangled_mask
    shared = build_wan21_disentangled_mask(horizon=60, video_seq_len=34, reference_tokens=2)
    assert shared[:60, :60].all() and shared[60:120, 60:120].all()
    assert not shared[:60, 60:120].any()
    assert not shared[60:120, :60].any()


def test_config_rejects_changed_queries_or_inconsistent_horizon():
    cfg = config()
    assert long_sequence_config(cfg)["num_encoder_chunks"] == 5
    cfg.disentangled_stage1["long_sequence"]["encoder_chunk_horizon"] = 60
    with pytest.raises(ValueError):
        long_sequence_config(cfg)
