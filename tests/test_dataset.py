"""End-to-end CPU tests for the unified MoBridge dataset format across Stage 1 and Stage 2."""
import json
from pathlib import Path

import av
import numpy as np
import pytest
from omegaconf import OmegaConf
import torch

from mobridge.data.cross_pair import (
    CrossPairCollator,
    ExternalCrossCollator,
    ExternalCrossDataset,
    ExternalCrossSampler,
    build_cross_pair_protocol,
)
from mobridge.data.dataset import _opening, build_datasets, stage2_caption
from mobridge.training.collate import collate_batch, restore_uint8_video_batch

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("egodex", "egovid", "agibot", "realsource", "galaxea_r1lite")


def _write_mp4(path: Path, num_frames: int = 61, width: int = 64, height: int = 48, fps: int = 30):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        for i in range(num_frames):
            rgb = np.full((height, width, 3), (i * 4) % 256, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _write_synthetic_dataset(root: Path, clips_per_source: int = 2, num_frames: int = 61):
    horizon = num_frames - 1
    stats = {
        "action": {"q01": [-1.0] * 80, "q99": [1.0] * 80, "passthrough": []},
        "proprio": {"q01": [-1.0] * 102, "q99": [1.0] * 102, "passthrough": [100, 101]},
        "camera": {"q01": [-1.0] * 9, "q99": [1.0] * 9, "passthrough": []},
        "opening_bounds": {
            s: {"low_m": [0.0, 0.0], "high_m": [0.1, 0.1]} for s in SOURCES
        },
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "stats.json").write_text(json.dumps(stats), encoding="utf-8")

    video_rel = "videos/clip.mp4"
    _write_mp4(root / video_rel, num_frames=num_frames)

    train_lines, val_lines = [], []
    for s_idx, source in enumerate(SOURCES):
        is_human = source in ("egodex", "egovid")
        for c_idx in range(clips_per_source):
            cid = f"{source}_{c_idx:03d}"
            label_rel = f"labels/{cid}.npz"
            label_path = root / label_rel
            label_path.parent.mkdir(parents=True, exist_ok=True)

            actions_raw = np.zeros((horizon, 80), dtype=np.float32)
            actions_raw[:, 0:3] = 0.01 * (c_idx + 1)
            actions_raw[:, 3:9] = np.array([1, 0, 0, 0, 1, 0], dtype=np.float32)
            actions_raw[:, 10:13] = -0.01 * (c_idx + 1)
            actions_raw[:, 13:19] = np.array([1, 0, 0, 0, 1, 0], dtype=np.float32)
            action_valid = np.ones((horizon, 80), dtype=bool)
            if is_human:
                action_valid[:, [9, 19]] = False
            else:
                actions_raw[:, [9, 19]] = 0.05
                action_valid[:, 20:80] = False

            proprio_raw = np.zeros((1, 102), dtype=np.float32)
            proprio_raw[0, 3:9] = np.array([1, 0, 0, 0, 1, 0], dtype=np.float32)
            proprio_raw[0, 13:19] = np.array([1, 0, 0, 0, 1, 0], dtype=np.float32)
            proprio_raw[0, [9, 19]] = 0.04
            proprio_raw[0, 100:102] = 1.0 if is_human else 0.0
            proprio_mask = np.ones((1, 102), dtype=bool)

            camera_raw = np.zeros((horizon, 9), dtype=np.float32)
            camera_raw[:, 3:9] = np.array([1, 0, 0, 0, 1, 0], dtype=np.float32)
            camera_valid = np.ones((horizon, 9), dtype=bool)

            body_mask = np.zeros((num_frames, 256, 320), dtype=bool)
            body_mask[:, 64:192, 80:240] = True
            hand_mask = np.zeros((num_frames, 256, 320), dtype=bool)
            hand_mask[:, 96:160, 120:200] = True
            tcp_uv = np.full((num_frames, 2, 2), 128.0, dtype=np.float32)
            tcp_valid = np.ones((num_frames, 2), dtype=bool)
            opening_m = np.full((num_frames, 2), 0.04, dtype=np.float32)

            np.savez(
                label_path,
                actions_raw=actions_raw,
                action_valid_mask=action_valid,
                proprio_raw=proprio_raw,
                proprio_mask=proprio_mask,
                camera_raw=camera_raw,
                camera_valid_mask=camera_valid,
                frame_times_sec=np.arange(num_frames, dtype=np.float64) / 30.0,
                body_mask=body_mask,
                hand_mask=hand_mask,
                tcp_center_uv=tcp_uv,
                tcp_center_valid=tcp_valid,
                opening_m=opening_m,
                opening_valid=np.ones_like(opening_m, dtype=bool),
            )
            rec = {
                "id": cid,
                "source": source,
                "video": video_rel,
                "labels": label_rel,
                "episode_id": f"ep_{s_idx}_{c_idx}",
                "prompt": f"Detailed caption for {cid}",
            }
            train_lines.append(json.dumps(rec))
            if c_idx == 0:
                val_lines.append(json.dumps(rec))

    (root / "train.jsonl").write_text("\n".join(train_lines) + "\n", encoding="utf-8")
    (root / "val.jsonl").write_text("\n".join(val_lines) + "\n", encoding="utf-8")


def _load_stage_cfg(config_name: str, data_root: Path):
    cfg = OmegaConf.load(ROOT / "configs" / config_name)
    cfg.paths.data = str(data_root)
    cfg.paths.weights = str(data_root / "weights")
    cfg.paths.code = str(data_root / "external")
    OmegaConf.resolve(cfg)
    return cfg


def test_unified_dataset_stage1_and_stage2(tmp_path):
    data_root = tmp_path / "data"
    _write_synthetic_dataset(data_root, clips_per_source=2, num_frames=61)

    # --- Stage 1: slices 61f clips to 13f @ 320x256, disables captions ---
    cfg1 = _load_stage_cfg("stage1_13x256.yaml", data_root)
    train1, val1 = build_datasets(cfg1)
    assert len(train1) == 10 and len(val1) == 5
    s1_a = train1[0]
    s1_b = train1[4]
    assert s1_a["obs"].shape == (3, 256, 320)
    assert s1_a["future_obs"].shape == (12, 3, 256, 320)
    assert s1_a["actions"].shape == (12, 80)
    assert s1_a["camera"].shape == (12, 9)
    assert s1_a["frame_times_sec"].shape == (13,)
    assert s1_a["prompt"] == ""
    assert "decoder_obs" not in s1_a

    # Stage 1 in-microbatch cross-pair collator (robot-to-robot needs no MANO asset).
    proto1 = build_cross_pair_protocol(train1, pair_fraction=1.0)
    collate1 = CrossPairCollator(collate_batch, proto1, seed=42)
    robot_samples = [train1.sources["agibot"][0], train1.sources["realsource"][0]]
    batch1 = restore_uint8_video_batch(collate1(robot_samples))
    assert batch1["obs"].shape == (2, 3, 256, 320) and batch1["obs"].dtype == torch.float32
    assert batch1["actions"].shape == (2, 12, 80)
    assert "cross_pair" in batch1
    assert batch1["cross_pair"]["actions"].shape == (2, 12, 80)

    # --- Stage 2: reads full 61f dual-view (320x256 + 832x480), preserves captions ---
    cfg2 = _load_stage_cfg("stage2_61x480.yaml", data_root)
    train2, val2 = build_datasets(cfg2)
    assert len(train2) == 10 and len(val2) == 5
    s2 = train2[0]
    assert s2["obs"].shape == (3, 256, 320)
    assert s2["future_obs"].shape == (60, 3, 256, 320)
    assert s2["decoder_obs"].shape == (3, 480, 832)
    assert s2["decoder_future_obs"].shape == (60, 3, 480, 832)
    assert s2["actions"].shape == (60, 80)
    assert s2["frame_times_sec"].shape == (61,)
    assert s2["prompt"].startswith("Detailed caption for ")

    # Stage 2 external B->A sampler/dataset/collator over 4 microsteps (robot-only order).
    order_path = tmp_path / "robot_order.npy"
    np.save(order_path, np.asarray([4, 6, 8, 5], dtype=np.int64))
    proto2 = build_cross_pair_protocol(train2, pair_fraction=1.0)
    sampler = ExternalCrossSampler(train2, order_path=order_path, num_processes=1, batch_size=1, accumulation=4)
    ext_ds = ExternalCrossDataset(train2)
    ext_collate = ExternalCrossCollator(collate_batch, proto2, seed=42)
    batches = [ext_collate([ext_ds[req]]) for req in sampler]
    assert len(batches) == 4
    assert [b["external_motion_cross_slot"] for b in batches] == [0, 1, 2, 3]
    assert "cross_pair" not in batches[0] and "motion_donor" not in batches[0]
    assert "cross_pair" in batches[1] and "motion_donor" in batches[1]
    assert "cross_pair" not in batches[2] and "motion_donor" not in batches[2]
    assert "cross_pair" in batches[3] and "motion_donor" in batches[3]
    assert batches[1]["cross_pair"]["actions"].shape == (1, 60, 80)
    assert batches[1]["motion_donor"]["obs"].shape == (1, 3, 256, 320)
    assert "decoder_obs" not in batches[1]["motion_donor"]


def test_stage2_caption_preflight_and_text_cache_agree_stage1_ignores(tmp_path):
    _write_synthetic_dataset(tmp_path, clips_per_source=1, num_frames=13)
    cfg1 = _load_stage_cfg("stage1_13x256.yaml", tmp_path)
    cfg2 = _load_stage_cfg("stage2_61x480.yaml", tmp_path)
    val_path = tmp_path / "val.jsonl"
    records = [json.loads(line) for line in val_path.read_text().splitlines()]
    for bad in ("  ", None, 123):
        records[-1]["prompt"] = bad
        val_path.write_text("\n".join(map(json.dumps, records)))
        with pytest.raises(ValueError, match="val/galaxea_r1lite/galaxea_r1lite_000.*prompt"):
            build_datasets(cfg2)
    del records[-1]["prompt"]
    val_path.write_text("\n".join(map(json.dumps, records)))
    with pytest.raises(ValueError, match="Stage 2 requires"):
        build_datasets(cfg2)
    train, val = build_datasets(cfg1)
    assert val.sources["galaxea_r1lite"][0]["prompt"] == ""
    assert stage2_caption({"prompt": "  lift the tin\n"}, location="test") == "lift the tin"

    # A bad val-only label must not be hidden by a healthy train manifest. No RGB decode required.
    human = val.sources["egodex"]
    human.records[0] = dict(human.records[0], labels="labels/bad-val.npz")
    path = tmp_path / train.sources["egodex"].records[0]["labels"]
    with np.load(path, allow_pickle=False) as a:
        np.savez(tmp_path / "labels/bad-val.npz", **{k: a[k] for k in a.files if k != "opening_m"})
    assert train.sources["egodex"].check_records() == {"clips": 1, "valid_openings": 26, "total_openings": 26}
    with pytest.raises(ValueError, match="val/egodex/egodex_000.*opening_m"):
        human.check_records()
    with pytest.raises(ValueError, match="val/egodex/egodex_000.*opening_m"):
        human[0]


def test_metric_openings_mask_missing_hands_and_distinguish_closed_grasp():
    width = np.array([[0.0, np.nan], [.045, np.nan]], dtype=np.float32)
    valid = np.array([[True, False], [True, False]])
    conf = np.array([[.8, np.nan], [1., np.nan]], dtype=np.float32)
    def read(**kw):
        return _opening(kw, source="egovid", location="test", frames=2)
    observed, mask, weights = read(opening_m=width, opening_valid=valid, opening_confidence=conf)
    np.testing.assert_allclose(observed, [[0., 0.], [.045, 0.]])
    np.testing.assert_equal(mask, valid)
    np.testing.assert_allclose(weights, [[.8, 0.], [1., 0.]])
    with pytest.raises(ValueError, match="opening_valid"):
        read(opening_m=width)
    for bad_valid in (valid[:1], np.ones((2, 1), bool), valid.astype(np.uint8)):
        with pytest.raises(ValueError, match="opening_valid must be"):
            read(opening_m=width, opening_valid=bad_valid)
    for bad_width in (np.full_like(width, -.01), np.full_like(width, np.inf)):
        with pytest.raises(ValueError, match="finite and nonnegative"):
            read(opening_m=bad_width, opening_valid=valid)
    with pytest.raises(ValueError, match="confidence on valid"):
        read(opening_m=width, opening_valid=valid, opening_confidence=np.full_like(width, 1.1))
    assert not read(opening_m=width, opening_valid=valid & False)[1].any()


def test_robot_opening_fallback_preserves_metric_values_and_validity():
    p, a = np.zeros((1, 102), np.float32), np.zeros((1, 80), np.float32)
    p[:, [9,19]], a[:, [9,19]] = [.02, .06], [.03, np.nan]
    pm, am = np.ones_like(p, dtype=bool), np.ones_like(a, dtype=bool)
    am[0,19] = False
    labels = dict(proprio_raw=p, actions_raw=a, proprio_mask=pm, action_valid_mask=am)
    observed, valid, conf = _opening(labels, source="agibot", location="robot", frames=2)
    np.testing.assert_allclose(observed, [[.02, .06], [.03, 0.]])
    np.testing.assert_equal(valid, [[True, True], [True, False]])
    np.testing.assert_equal(conf, valid)
