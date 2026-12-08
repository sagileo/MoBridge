# Training Guide

MoBridge uses a **two-stage training curriculum** with identical trainable model architecture across both stages, enabling direct `strict=True` weight transfer from Stage 1 to Stage 2.

## Two-Stage Schedule

| Setting | Stage 1 ([`configs/stage1_13x256.yaml`](../configs/stage1_13x256.yaml)) | Stage 2 ([`configs/stage2_61x480.yaml`](../configs/stage2_61x480.yaml)) |
| --- | --- | --- |
| **Window & Resolution** | 13 frames @ 320×256 | 61 frames @ 832×480 (5×13f @ 320×256 encoder) |
| **Captions** | Disabled (`stage1_text_dropout_prob = 1.0`) | Detailed captions (`stage1_text_dropout_prob = 0.1`) |
| **Steps** | 10,000 | 5,000 |
| **Global Batch Size** | 1024 | 64 |
| **Reference Topology** | 4 nodes × 8 GPUs × `bs=8` × `accum=4` | 2 nodes × 8 GPUs × `bs=1` × `accum=4` |
| **Learning Rate** | `1e-4 → 1e-6` cosine (500 warmup steps) | `2e-5 → 1e-6` cosine (500 warmup steps) |
| **Data Sources** | 5 sources, balanced 20% each | 5 sources, balanced 20% each |
| **Cross-Pair Supervision** | In-microbatch hybrid reference (25%) | External B→A pairing on microsteps 2 & 4 |
| **Weight Initialization** | Pretrained Wan2.1 + 512-dim latent expert | Stage 1 final weights (`--init-weights`) |
| **Checkpoint / Eval Interval** | Every 1,000 steps | Every 500 steps |

Both stages train with DeepSpeed ZeRO-1 (`configs/zero1.json`), BF16 mixed precision, rank-32 LoRA on the Wan2.1 video DiT, dual feature masking on the visual encoder, and joint video / camera / shared-TCP+MANO flow-matching objectives.

The LR clock, eval/save cadence and step budget count successful optimizer
updates. Accumulation microsteps and skipped (overflow) updates do not advance
them; the sampler cursor still counts the batches consumed. The 500-step
warmup is therefore 500 updates on both 16 and 32 GPUs.

## Prerequisites

1. Install training dependencies:
   ```bash
   python -m pip install -r requirements-train.txt
   ```
2. Stage pretrained model assets under `weights/` and `external/` (see [README](../README.md#model-assets)), including official MANO models under `weights/mano/`.
3. Prepare your dataset in the unified format described in [docs/data.md](data.md) and export environment variables:
   ```bash
   export MOBRIDGE_WEIGHTS="$PWD/weights"
   export MOBRIDGE_EXTERNAL="$PWD/external"
   export MOBRIDGE_DATA="$PWD/data"
   export SMPLX_PACKAGE="$(python -c 'import pathlib, smplx; print(pathlib.Path(smplx.__file__).resolve().parent)')"
   ```
4. Build the 512-dim latent expert initializer once on CPU:
   ```bash
   python scripts/prepare_expert.py --config configs/stage1_13x256.yaml
   ```
   This writes `weights/LatentDiT_from_Wan21_I2V14B_512hdim.pt`.

## CPU Pre-Flight Checks

Validate configuration and dataset manifests before launching multi-node jobs:

```bash
# Config only (no data or GPU required)
python scripts/train.py --config configs/stage1_13x256.yaml --check-config
python scripts/train.py --config configs/stage2_61x480.yaml --check-config

# Full manifest, stats, and base Wan2.1 asset check
python scripts/train.py --config configs/stage1_13x256.yaml --check-data
python scripts/train.py --config configs/stage2_61x480.yaml --check-data
```

## Stage 1: 13-Frame 256p Training (10,000 Steps)

Run `scripts/train.sh` on every node with the same `MASTER_ADDR` and each node's `NODE_RANK` (`0 .. NNODES-1`). Make sure `--output-dir` is on shared storage visible to all nodes.

```bash
# Example: 4 nodes x 8 GPUs x batch_size 8 x grad_accum 4 = global batch 1024
export MASTER_ADDR=node0.example.org
export MASTER_PORT=29600

# On node r (r = 0, 1, 2, 3):
NNODES=4 GPUS_PER_NODE=8 NODE_RANK=$r \
  bash scripts/train.sh \
    --config configs/stage1_13x256.yaml \
    --output-dir outputs/stage1_13x256
```

To use a different node count while keeping global batch size 1024, override `--batch-size` and/or `--grad-accum` so that `NNODES * GPUS_PER_NODE * batch_size * grad_accum == 1024`.

Stage 1 uses empty text embeddings only (`stage1_text_dropout_prob: 1.0`), so no caption precomputation is needed.

## Stage 2: 61-Frame 480p Training (5,000 Steps)

### Optional: Precompute UMT5 Text Embeddings

Stage 2 trains with per-clip captions (`stage1_text_dropout_prob: 0.1`). Embeddings are cached automatically on first use under `data/text_cache/`, or you can precompute them once beforehand:

```bash
python scripts/prepare_text_cache.py --config configs/stage2_61x480.yaml
```

### Launch Stage 2

Initialize from the Stage 1 weights checkpoint via `--init-weights` (fresh optimizer and cosine schedule):

```bash
# Example: 2 nodes x 8 GPUs x batch_size 1 x grad_accum 4 = global batch 64
export MASTER_ADDR=node0.example.org
export MASTER_PORT=29600

# On node r (r = 0, 1):
NNODES=2 GPUS_PER_NODE=8 NODE_RANK=$r \
  bash scripts/train.sh \
    --config configs/stage2_61x480.yaml \
    --init-weights outputs/stage1_13x256/checkpoints/weights/step_010000.pt \
    --output-dir outputs/stage2_61x480
```

In Stage 2, external B→A cross-pair supervision requires `--batch-size 1` and `--grad-accum 4` (microsteps 2 and 4 pair a motion donor onto the target clip).

## Outputs and Resuming

Each training run writes to `<output_dir>`:

- `config.yaml` — Resolved configuration snapshot.
- `sample_order_seed<seed>.npy` and its sibling `.json` — deterministic sample order and its data/recipe/checksum receipt.
- `checkpoints/weights/step_NNNNNN.pt` — Portable weights-only checkpoints (usable with `--init-weights` or `scripts/infer.py` for Stage 2).
- `checkpoints/state/step_NNNNNN/` — Full DeepSpeed optimizer/scheduler/RNG state for exact resume.
- `eval/step_NNNNNN/` — Periodic validation metrics and generated sample videos.

To resume an interrupted run with the **same** world size, batch size, and data manifests:

```bash
NNODES=2 GPUS_PER_NODE=8 NODE_RANK=$r \
  bash scripts/train.sh \
    --config configs/stage2_61x480.yaml \
    --output-dir outputs/stage2_61x480 \
    --resume outputs/stage2_61x480/checkpoints/state/step_002500
```

Exact resume verifies the SHA-256 of the **contents** of both JSONL manifests
and the normalization statistics, including train/val row order, captions and
label/video references. Even a whitespace-only edit changes this identity.
The regenerated sample-order contract and actual index array must match the
stored receipt; the checkpoint also binds this contract. Keep the dataset
immutable during training: this check does **not** hash every referenced MP4,
NPZ, MANO asset or text embedding. Old full states without these identities
cannot establish an exact resume. Restore the original inputs, or use
`--init-weights <weights.pt>` with a **new** output directory to start a new
optimizer/scheduler and sampling phase; do not edit receipts to force reuse.

Set `tracking.enabled: true` (with `backend: wandb` or `swanlab`) in the config to log metrics to an experiment tracker.
