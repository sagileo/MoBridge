# Inference Guide

`scripts/infer.py` generates a **61-frame, 832×480** video from a single target RGB image and one or two driving RGB videos. No target future frames, proprioception, or hand/robot labels are required at inference time.

## Basic Usage

### Shared motion and camera source

```bash
python scripts/infer.py \
  --checkpoint "$MOBRIDGE_WEIGHTS/mobridge.pt" \
  --motion-source inputs/driving.mp4 \
  --target-image inputs/target.png \
  --target-embodiment egodex \
  --prompt "A hand lifts a closed tea tin from a wooden counter." \
  --steps 30 --seed 42 \
  --output outputs/result.mp4
```

### Separate motion and camera sources

Pass `--camera-source` to transfer manipulation motion from one clip and camera motion from another:

```bash
python scripts/infer.py \
  --checkpoint "$MOBRIDGE_WEIGHTS/mobridge.pt" \
  --motion-source inputs/hand_motion.mp4 \
  --camera-source inputs/camera_pan.mp4 \
  --target-image inputs/robot.png \
  --target-embodiment agibot \
  --steps 30 --seed 42 \
  --output outputs/split_transfer.mp4
```

When two sources are given, their 61 sampled frame timestamps must match (within 5 ms tolerance); the script does not implicitly warp or retime either clip. To keep the target camera fixed while transferring manipulation motion from `--motion-source`, pass `--static-camera` instead of `--camera-source`.

## Key Options

| Flag | Default | Description |
| --- | --- | --- |
| `--config` | `configs/stage2_61x480.yaml` | Model and asset path configuration. |
| `--checkpoint` | *(required)* | Trained Stage 2 (`61f 480p`) portable weights file (`mobridge_weights_v1`). |
| `--motion-source` | *(required)* | Driving video providing manipulation motion (and camera motion if `--camera-source` and `--static-camera` are omitted). Must have at least `start + 60 * stride + 1` frames. |
| `--camera-source` | `None` | Optional second video providing camera motion. Mutually exclusive with `--static-camera`. |
| `--static-camera` | `False` | Repeat the target first frame as the camera source (static camera prior, e.g., for stationary robot cameras). Mutually exclusive with `--camera-source`. |
| `--target-image` | *(required)* | First-frame RGB image of the target scene/embodiment. |
| `--target-embodiment` | *(required)* | Target embodiment routing ID: `egodex`, `egovid` (human), `agibot`, `realsource`, or `galaxea_r1lite`. |
| `--target-view` | `resize` | How the target image is mapped to 832×480: `resize` (preserve full frame) or `center_crop` (aspect-preserving center crop). |
| `--start`, `--stride` | `0`, `1` | Starting frame ordinal and temporal stride for `--motion-source`. |
| `--camera-start`, `--camera-stride` | `0`, `1` | Starting frame ordinal and stride for `--camera-source`. |
| `--source-fps` | native PTS | Optional constant FPS override for clips lacking valid presentation timestamps. |
| `--prompt` / `--prompt-file` | `""` | Text prompt string or UTF-8 text file (mutually exclusive). |
| `--steps`, `--seed` | `30`, `42` | Number of flow-matching denoising steps and RNG seed. |
| `--noise-backend` | `default` | Initial noise RNG backend: `default` (deterministic cross-GPU Philox), `native` (current-device PyTorch GPU), or `cpu`. |
| `--text-cfg`, `--motion-cfg`, `--camera-cfg` | `1.0` | Classifier-free guidance scales for text, motion latents, and camera latents. |
| `--output` | `outputs/generated.mp4` | Output `.mp4` path under the repo's `outputs/` directory by default (refuses to overwrite existing files). |
| `--comparison-output` | `<output>_comparison.mp4` | Side-by-side comparison `.mp4` path (`[Source \| Generated]` or `[Motion Source \| Camera Source \| Generated]`). |
| `--no-comparison` | `False` | Skip generating the side-by-side comparison video. |
| `--check-inputs` | `False` | Decode and validate inputs on CPU without loading weights or GPU. |

## Inspecting Checkpoints

Training automatically saves portable weights files under `<output_dir>/checkpoints/weights/step_NNNNNN.pt`. You can inspect or re-export a checkpoint on CPU with:

```bash
python -m mobridge.checkpoint weights/mobridge.pt
python -m mobridge.checkpoint path/to/raw_weights.pt --output weights/mobridge.pt
```

`scripts/infer.py` validates the checkpoint architecture and stage (`stage2_61x480`) before loading.
