"""CPU regression tests of the public unified-data resume contract."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from mobridge.data.cross_pair import ExternalCrossSampler
from mobridge.data.sampling import ManifestSampler, save_or_load_order
from mobridge.training.phase import manifest_identity, require_resume_identity


def _inputs(tmp_path):
    data = SimpleNamespace(data_root=tmp_path, get=lambda key: None)
    for name in ("train.jsonl", "val.jsonl"):
        (tmp_path / name).write_text('{"id":"one","prompt":"grasp"}\n')
    (tmp_path / "stats.json").write_text('{"q99":[1.0]}')
    return data


@pytest.mark.parametrize("name,key", [("train.jsonl", "train_manifest"), ("val.jsonl", "val_manifest"),
                                      ("stats.json", "stats_path")])
def test_files_changed_in_place_cannot_resume(tmp_path, name, key):
    data = _inputs(tmp_path)
    before = manifest_identity(data)
    saved = dict(data_identity=before, sample_order_fingerprint="old")
    require_resume_identity(saved, manifest_identity(data), "old")
    # Same name, same clip ID, same file length; only file contents changed.
    path = tmp_path / name
    path.write_text(path.read_text().replace("grasp", "place").replace("1.0", "2.0"))
    with pytest.raises(ValueError, match=key):
        require_resume_identity(saved, manifest_identity(data), "old")


def test_unbound_full_state_and_mismatched_order_fail(tmp_path):
    identity = manifest_identity(_inputs(tmp_path))
    with pytest.raises(ValueError, match="init-weights"):
        require_resume_identity({}, identity)
    with pytest.raises(ValueError, match="sample-order"):
        require_resume_identity(dict(data_identity=identity, sample_order_fingerprint="a"), identity, "b")


def test_order_receipt_and_array_both_checked(tmp_path):
    data = _inputs(tmp_path)
    dataset = SimpleNamespace(source_names=["egodex"], datasets=[list(range(4))],
                              offsets=[0], data_fingerprint="same-ids")
    path = tmp_path / "sample_order_seed42.npy"
    def make():
        return save_or_load_order(dataset, path, {"egodex": 1.0}, seed=42, sample_budget=16,
                                  data_identity=manifest_identity(data))
    _, first = make()
    assert make()[1] == first
    assert json.loads(path.with_suffix(".json").read_text())["fingerprint"] == first["fingerprint"]
    (tmp_path / "val.jsonl").write_text("changed-in-place")
    with pytest.raises(ValueError, match="identity changed"):
        make()
    _inputs(tmp_path)
    arr = np.load(path)
    arr[0] = (arr[0] + 1) % 4
    np.save(path, arr)
    with pytest.raises(ValueError, match="values or dtype"):
        make()
    path.with_suffix(".json").unlink()
    with pytest.raises(ValueError, match="unbound sample order"):
        make()


@pytest.mark.parametrize("kind", [ManifestSampler, ExternalCrossSampler])
def test_restore_consumed_offset_in_later_epochs(tmp_path, kind):
    path = tmp_path / "order.npy"
    np.save(path, np.arange(32, dtype=np.int64))
    sampler = kind(None, order_path=path, num_processes=2, accumulation=4)
    sampler.set_epoch(3)
    full = list(sampler)
    sampler.set_resume_offset(4)
    sampler.set_epoch(3)  # Accelerate repeats the current epoch at iteration start.
    assert len(sampler) == 24 and list(sampler) == full[8:]
    sampler.set_epoch(4)
    assert len(sampler) == 32 and list(sampler) == full
