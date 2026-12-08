"""Native I2V exact attention partition; no production weights/GPU required."""
import pytest
import torch

from test_wan21_disentangled import model_and_batch
from mobridge.models.wan21_disentangled import build_wan21_disentangled_mask
from mobridge.models.wan22.wan_video_dit import flash_attention


@pytest.mark.parametrize("latent_frames", [3, 9])  # 9 / 33 RGB frames
@pytest.mark.parametrize("drop", ["none", "mixed", "all", "motion", "camera"])
def test_partition_matches_dense_outputs_and_all_qkv_gradients(latent_frames, drop):
    torch.manual_seed(81)
    model, _ = model_and_batch()
    horizon, nr = 2, 3
    nl = na = 2 * horizon
    nv = nr * (1 + latent_frames)
    keep = {"mixed": torch.tensor([True, False]), "all": torch.tensor([False, False])}.get(drop)
    mask = build_wan21_disentangled_mask(
        horizon=horizon, video_seq_len=nv, reference_tokens=nr,
        latent_keep=keep, drop_motion=drop == "motion", drop_camera=drop == "camera")
    generation = slice(nl + nr, nl + nv)
    indices = torch.tensor(list(range(nl + nr)) + list(range(nl + nv, nl + nv + na)))
    # Assert the builder's contract: neither direction crosses this partition,
    # including latent dropout / CFG ablations. No runtime CUDA scalar reads.
    assert mask[..., generation, generation].all()
    assert not mask[..., generation, :].index_select(-1, indices).any()
    assert not mask[..., :, generation].index_select(-2, indices).any()
    assert mask.any(-1).all()
    small_mask = mask.index_select(-2, indices).index_select(-1, indices)
    if mask.ndim == 3:
        small_mask = small_mask[:, None]
    qkv = [tuple(torch.randn(2, n, 12, requires_grad=True) for _ in range(3))
           for n in (nl, nv, na)]
    dense_qkv = [tuple(t.detach().clone().requires_grad_() for t in values) for values in qkv]
    actual = model.mot._native_i2v_attention(qkv, nr, small_mask)
    expected = flash_attention(
        *(torch.cat([values[i] for values in dense_qkv], 1) for i in range(3)),
        num_heads=2, ctx_mask=mask[:, None] if mask.ndim == 3 else mask).split((nl, nv, na), 1)
    probes = [torch.randn_like(value) for value in actual]
    sum((value * probe).sum() for value, probe in zip(actual, probes)).backward()
    sum((value * probe).sum() for value, probe in zip(expected, probes)).backward()
    for value, reference in zip(actual, expected):
        torch.testing.assert_close(value, reference, atol=2e-6, rtol=2e-5)
    for values, references in zip(qkv, dense_qkv):
        for value, reference in zip(values, references):
            torch.testing.assert_close(value.grad, reference.grad, atol=3e-6, rtol=3e-5)


def test_partition_uses_unmasked_generation_and_smaller_prefix(monkeypatch):
    import mobridge.models.wan22.mot as module
    model, _ = model_and_batch()
    nl, nr, ng, na = 4, 3, 27, 4
    qkv = [tuple(torch.randn(2, n, 12) for _ in range(3)) for n in (nl, nr + ng, na)]
    calls = []
    def record(q, k, v, num_heads, ctx_mask=None):
        calls.append((q.shape[1], k.shape[1], None if ctx_mask is None else tuple(ctx_mask.shape)))
        return torch.zeros_like(q)
    monkeypatch.setattr(module, "flash_attention", record)
    mask = torch.ones(2, 1, nl + nr + na, nl + nr + na, dtype=torch.bool)
    output = model.mot._native_i2v_attention(qkv, nr, mask)
    assert calls == [(ng, ng, None), (nl + nr + na, nl + nr + na, (2, 1, 11, 11))]
    assert [value.shape[1] for value in output] == [nl, nr + ng, na]


def test_one_generation_frame_partition_matches_dense():
    # Action-only inference still builds an isolated G0 alongside R.
    model, _ = model_and_batch()
    nl, nr, na = 4, 2, 4
    qkv = [tuple(torch.randn(2, n, 12) for _ in range(3)) for n in (nl, 2 * nr, na)]
    mask = build_wan21_disentangled_mask(horizon=2, video_seq_len=2 * nr, reference_tokens=nr)
    indices = torch.tensor(list(range(nl + nr)) + list(range(nl + 2 * nr, nl + 2 * nr + na)))
    actual = model.mot._native_i2v_attention(qkv, nr, mask[indices[:, None], indices[None]])
    expected = flash_attention(
        *(torch.cat([values[i] for values in qkv], 1) for i in range(3)),
        num_heads=2, ctx_mask=mask).split((nl, 2 * nr, na), 1)
    for value, reference in zip(actual, expected):
        torch.testing.assert_close(value, reference, atol=2e-6, rtol=2e-5)
