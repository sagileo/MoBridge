import pytest
import torch
from mobridge.noise import SHAPES, initial_noise


def test_local_rng_order_and_no_global_rng_mutation():
    state = torch.random.get_rng_state()
    gen = torch.Generator().manual_seed(42)
    result = initial_noise("cpu", 42, "cpu")
    assert list(result) == ["video", "action", "camera"]
    for name, shape in SHAPES.items():
        assert torch.equal(result[name], torch.randn(shape, dtype=torch.float32, generator=gen))
    assert torch.equal(torch.random.get_rng_state(), state)


def test_default_backend_requires_cuda_and_valid_seed():
    with pytest.raises(ValueError, match="CUDA device"):
        initial_noise("default", 42, "cpu")
    with pytest.raises(ValueError, match="64-bit"):
        initial_noise("default", -1, "cuda")
