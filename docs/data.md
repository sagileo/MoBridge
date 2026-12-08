# Unified Data Format

MoBridge reads a single unified clip format for both training stages across all five supported sources (`egodex`, `egovid`, `agibot`, `realsource`, `galaxea_r1lite`).

A **single 61-frame dataset** serves both stages:
- **Stage 1** (`13f @ 320×256`) slices the first 13 frames (`[:13]` frames, `[:12]` action/camera transitions) and ignores captions.
- **Stage 2** (`61f @ 832×480`) reads the full 61-frame window (60 transitions), decodes dual-resolution views (320×256 encoder + 832×480 decoder), and uses the `prompt` field.

## Directory Layout

```text
data/
  stats.json        # Global q01/q99 affine normalization & per-source opening bounds
  train.jsonl       # Training split manifest (one JSON object per line)
  val.jsonl         # Validation split manifest (one JSON object per line)
  videos/           # Original RGB .mp4 clips
  labels/           # Per-clip .npz label archives
  text_cache/       # Auto-populated UMT5 text embeddings (Stage 2)
```

## Split Manifests (`train.jsonl`, `val.jsonl`)

Each line is a JSON object describing one clip window. Relative `video` and `labels` paths are resolved against `data_root`.

```json
{
  "id": "egodex_000123",
  "source": "egodex",
  "video": "videos/egodex/000123.mp4",
  "labels": "labels/egodex/000123.npz",
  "start_frame": 0,
  "frame_stride": 1,
  "episode_id": "ep_000123",
  "task": "lift_tea_tin",
  "prompt": "My open right hand cups the sides of a small closed tea tin and lifts it from the counter."
}
```

| Field | Required | Description |
| --- | --- | --- |
| `id` | Yes | Unique clip identifier. |
| `source` | Yes | One of `egodex`, `egovid`, `agibot`, `realsource`, `galaxea_r1lite`. |
| `video` | Yes | Path to an RGB `.mp4` with at least `start_frame + (T - 1) * frame_stride + 1` frames. |
| `labels` | Yes | Path to the corresponding `.npz` label archive. |
| `start_frame` | No (`0`) | First frame ordinal to decode from `video`. |
| `frame_stride` | No (`1`) | Temporal stride between decoded frames. |
| `episode_id` | No (`id`) | Episode identifier used to prevent same-episode cross-pairing. |
| `task` | No (`source`) | Task name for logging/evaluation grouping. |
| `prompt` | Stage 2: yes; Stage 1: no | A non-blank string for each enabled Stage 2 train and validation clip. Data loading and T5 preparation strip surrounding whitespace identically. Random text dropout is applied by the model; an absent annotation is not a dropout example. Stage 1 ignores this field. |

## Normalization Statistics (`stats.json`)

`stats.json` defines shared `q01`/`q99` affine bounds mapping raw values linearly to `[-1, 1]` (with optional `passthrough` channel indices kept unscaled), plus metric opening bounds in meters for cross-pair retargeting:

```json
{
  "action":  {"q01": [...80 floats...],  "q99": [...80 floats...],  "passthrough": []},
  "proprio": {"q01": [...102 floats...], "q99": [...102 floats...], "passthrough": [100, 101]},
  "camera":  {"q01": [...9 floats...],   "q99": [...9 floats...],   "passthrough": []},
  "opening_bounds": {
    "egodex":         {"low_m": [0.01, 0.01], "high_m": [0.11, 0.11]},
    "egovid":         {"low_m": [0.01, 0.01], "high_m": [0.11, 0.11]},
    "agibot":         {"low_m": [0.00, 0.00], "high_m": [0.09, 0.09]},
    "realsource":     {"low_m": [0.00, 0.00], "high_m": [0.09, 0.09]},
    "galaxea_r1lite": {"low_m": [0.00, 0.00], "high_m": [0.09, 0.09]}
  }
}
```

All `q99` entries must be strictly greater than `q01`, and `high_m > low_m` for both `[left, right]` hands/grippers.

## Per-Clip Label Archive (`.npz`)

Let `T` be the clip length (`T = 61` for joint Stage 1 + Stage 2 datasets; `T >= 13` for Stage 1 only) and `H = T - 1` be the action horizon (`H = 60` or `12`).

| Key | Dtype | Shape | Required | Semantics |
| --- | --- | --- | --- | --- |
| `actions_raw` | `float32` | `[H, 80]` | Yes | Per-step bimanual action in frame-0 camera coordinates (layout below). |
| `action_valid_mask` | `bool` | `[H, 80]` | Yes | Valid annotation mask for `actions_raw`. |
| `action_confidence` | `float32` | `[H, 80]` | No | Per-channel weights in `[0, 1]` (defaults to `action_valid_mask`). |
| `proprio_raw` | `float32` | `[1, 102]` | Yes | Frame-0 proprioceptive state and MANO shape condition (layout below). |
| `proprio_mask` | `bool` | `[1, 102]` | Yes | Valid annotation mask for `proprio_raw`. |
| `proprio_confidence` | `float32` | `[1, 102]` | No | Per-channel weights (defaults to `proprio_mask`). |
| `camera_raw` | `float32` | `[H, 9]` | Yes | Frame-0 relative camera pose: translation `(3)` + 6D rotation `(6)`. |
| `camera_valid_mask` | `bool` | `[H, 9]` | Yes | Valid annotation mask for `camera_raw`. |
| `frame_times_sec` | `float64` | `[T]` | Yes | Strictly increasing frame timestamps in seconds. |
| `frame_times_valid` | `bool` | `[T]` | No | Timestamp validity mask (defaults to all `True`). |
| `body_mask` | `bool` | `[T, 256, 320]` | Yes | Foreground actor/robot body mask at encoder resolution (`320×256`). |
| `hand_mask` | `bool` | `[T, 256, 320]` | Yes | Foreground hand/end-effector mask at encoder resolution (`320×256`). |
| `tcp_center_uv` | `float32` | `[T, 2, 2]` | Yes | Left/right TCP `(u, v)` pixel centers on the `320×256` encoder grid. |
| `tcp_center_valid` | `bool` | `[T, 2]` | Yes | Validity flags for left/right `tcp_center_uv`. |
| `opening_m` | `float32` | `[T, 2]` | Human: yes | For EgoDex/EgoVid, metric left/right fingertip opening derived from the fitted hand. Valid entries must be finite and nonnegative (meters). Robots may omit the explicit opening fields only when raw gripper channels 9/19 already store metric widths, not a unitless command. |
| `opening_valid` | `bool` | `[T, 2]` | Human: yes | Explicit per-hand/per-frame validity. Missing/occluded entries may be false for an entire hand or window; false entries receive zero loss weight. Zero meters with true validity is a valid closed grasp. For explicit robot widths, omitted validity is inferred from finite nonnegative values. |
| `opening_confidence` | `float32` | `[T, 2]` | No | Optional confidence in [0, 1] on valid openings (defaults to the validity mask for explicit widths). |

### Channel Layout (`80-D` Action & `102-D` Proprio)

- **`actions_raw` (`80-D`)**:
  - `[0:9]` — Left TCP relative translation `(3)` + 6D rotation `(6)` in frame-0 camera coordinates.
  - `[9]` — Left gripper state (active for robots; structural padding `0` for humans).
  - `[10:19]` — Right TCP relative translation `(3)` + 6D rotation `(6)`.
  - `[19]` — Right gripper state (active for robots; structural padding `0` for humans).
  - `[20:50]` / `[50:80]` — Left / right 30-D MANO PCA hand pose coefficients (active for humans; structural padding `0` for robots).
- **`proprio_raw` (`102-D`)**:
  - `[0:20]` — Frame-0 left/right TCP pose + gripper in the same 20-D layout.
  - `[20:80]` — Frame-0 left/right 30-D MANO PCA pose coefficients.
  - `[80:100]` — Fixed left/right 10-D MANO shape parameters (`betas`).
  - `[100:102]` — Left/right MANO state validity flags (`0.0` or `1.0`).

## Validating a Dataset

After preparing `stats.json`, `train.jsonl`, `val.jsonl`, videos, and `.npz` labels, run the CPU preflight:

```bash
MOBRIDGE_DATA="$PWD/data" python scripts/train.py --config configs/stage1_13x256.yaml --check-data
MOBRIDGE_DATA="$PWD/data" python scripts/train.py --config configs/stage2_61x480.yaml --check-data
```

The checks cover all enabled train and validation records: manifest captions, video/label file presence, mandatory NPZ keys, per-frame opening supervision for the stage, normalizer statistics and base model headers. Inspect the reported valid/total openings (frame × side) by source and split: an explicitly all-invalid clip is allowed but provides no opening supervision. The checks do **not** decode all video frames, inflate all segmentation arrays or run a model forward.
