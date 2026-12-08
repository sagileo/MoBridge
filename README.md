<h1 align="center">MoBridge: Learning Transferable Latent Actions for Cross-Embodiment World Modeling</h1>

<p align="center">
  Henglei Lv<sup>1,2</sup> &nbsp;&middot;&nbsp;
  Bailin Deng<sup>3</sup> &nbsp;&middot;&nbsp;
  Xiaoqiang Liu<sup>4</sup> &nbsp;&middot;&nbsp;
  Yan Zhou<sup>4</sup> &nbsp;&middot;&nbsp;
  Pengfei Wan<sup>4</sup> &nbsp;&middot;&nbsp;
  Lin Gao<sup>1,2,*</sup>
</p>

<p align="center">
  <sup>1</sup>Institute of Computing Technology, Chinese Academy of Sciences &nbsp;&middot;&nbsp;
  <sup>2</sup>University of Chinese Academy of Sciences<br>
  <sup>3</sup>Cardiff University &nbsp;&middot;&nbsp;
  <sup>4</sup>KlingAI Research<br>
  <sub><sup>*</sup>Corresponding author</sub>
</p>

<p align="center">
  <a href="https://sagileo.github.io/MoBridge/"><img src="https://img.shields.io/badge/%F0%9F%8C%90%20Project-MoBridge-2f8de4" alt="Project Page"></a>
  <a href="https://sagileo.github.io/MoBridge/assets/paper/MoBridge.pdf"><img src="https://img.shields.io/badge/%F0%9F%93%84%20Paper-MoBridge-2ea44f" alt="Paper PDF"></a>
  <!-- Replace href with your arXiv URL once available -->
  <a href=""><img src="https://img.shields.io/badge/arXiv-MoBridge-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://github.com/sagileo/MoBridge"><img src="https://img.shields.io/badge/GitHub-MoBridge-181717?logo=github&logoColor=white" alt="GitHub"></a>
  <a href="https://huggingface.co/sagileo/MoBridge"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-MoBridge-FFD21E" alt="Hugging Face"></a>
</p>

<p align="center">
  <img src="assets/teaser.png" alt="MoBridge teaser: cross-scene and cross-embodiment motion transfer" width="100%">
</p>

MoBridge is an end-to-end latent-action world model that transfers egocentric hand/robot manipulation and camera motion to a new scene or embodiment from a driving **motion video**, an optional **camera video**, and a single **target image**.

The model encodes five overlapping 13-frame control chunks at 320×256 and jointly generates a continuous 61-frame 832×480 video conditioned on the target first frame, text prompt, and disentangled body-motion and camera latents.

<p align="center">
  <img src="assets/pipeline.png" alt="MoBridge architecture overview" width="100%">
</p>

## Installation

Requires Linux, Python 3.10+, CUDA toolkit (`nvcc`), FFmpeg, and a BF16-capable NVIDIA CUDA GPU for inference and training (CPU is sufficient for input checks and unit tests).

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

For training and unit tests, also install:

```bash
python -m pip install -r requirements-train.txt
```

## Model Assets

Pretrained weights and external encoder repositories are not bundled. Place them under `weights/` and `external/` (or set `MOBRIDGE_WEIGHTS` and `MOBRIDGE_EXTERNAL`):

| Default path | Source / Role |
| --- | --- |
| `weights/mobridge.pt` | Trained MoBridge 61-frame 832×480 checkpoint from [sagileo/MoBridge](https://huggingface.co/sagileo/MoBridge). |
| `weights/Wan2.1-I2V-14B-480P/` | [Wan2.1-I2V-14B-480P](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P) (DiT, CLIP, Wan2.1 VAE, UMT5-XXL, tokenizer). |
| `weights/Wan2.2-TI2V-5B/Wan2.2_VAE.pth` | Only the Wan2.2 VAE file from [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) (used by the encoder; full Wan2.2 weights are not needed). |
| `external/lingbot-vla-v2/`, `weights/dino_video/` | [LingBot-VLA v2](https://github.com/robbyant/lingbot-vla-v2) DINO-Video encoder and [teacher weights](https://huggingface.co/robbyant/lingbot-vla-v2-6b/tree/main/dino_video). |
| `external/vjepa2/`, `weights/vjepa2_1_vitG_384.pt` | [V-JEPA 2.1](https://github.com/facebookresearch/vjepa2) ViT-G/16 384 checkpoint. |
| `weights/LatentDiT_from_Wan21_I2V14B_512hdim.pt` | *Training only.* Generated once from Wan2.1 via `python scripts/prepare_expert.py`. |
| `weights/mano/` | *Training only.* Official MANO hand models (`MANO_LEFT.pkl`, `MANO_RIGHT.pkl`). |

From the repository root, fetch the inference assets once (requires Git, curl and the Hugging Face CLI):

```bash
export MOBRIDGE_WEIGHTS="${MOBRIDGE_WEIGHTS:-$PWD/weights}"
export MOBRIDGE_EXTERNAL="${MOBRIDGE_EXTERNAL:-$PWD/external}"
mkdir -p "$MOBRIDGE_WEIGHTS" "$MOBRIDGE_EXTERNAL"
hf download sagileo/MoBridge mobridge.pt --local-dir "$MOBRIDGE_WEIGHTS"
hf download Wan-AI/Wan2.1-I2V-14B-480P --local-dir "$MOBRIDGE_WEIGHTS/Wan2.1-I2V-14B-480P"
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir "$MOBRIDGE_WEIGHTS/Wan2.2-TI2V-5B"
hf download robbyant/lingbot-vla-v2-6b dino_video/config.yaml dino_video/teacher_step_10000.pth --local-dir "$MOBRIDGE_WEIGHTS"
git clone https://github.com/robbyant/lingbot-vla-v2.git "$MOBRIDGE_EXTERNAL/lingbot-vla-v2"
git -C "$MOBRIDGE_EXTERNAL/lingbot-vla-v2" checkout --detach 15ca0d850f0ef9d1617957da00245e6ee7d6d672
git clone https://github.com/facebookresearch/vjepa2.git "$MOBRIDGE_EXTERNAL/vjepa2"
curl -fL --retry 3 https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitG_384.pt -o "$MOBRIDGE_WEIGHTS/vjepa2_1_vitG_384.pt"
```

## Quickstart Demo

The [bundled demos](examples/README.md) use 61 frames at 832×480, 30 Euler steps and seed 42. The launcher reads each example's guidance scales and camera mode from its `case.json`; `release_book` holds the camera fixed (`--static-camera`). Run `bash scripts/demo.sh --list` to see the available inputs.

Generated videos are saved by default under `outputs/` as both `outputs/<case>.mp4` and a side-by-side comparison video `outputs/<case>_comparison.mp4` (`[Motion & Camera Source | Generated]` for single-source, or `[Motion Source | Camera Source | Generated]` for split-source).

```bash
# Validate demo inputs on CPU (no weights or GPU required)
bash scripts/demo.sh --all --check-inputs

# Run the default tea_tin demo -> outputs/tea_tin.mp4 & outputs/tea_tin_comparison.mp4
CUDA_VISIBLE_DEVICES=0 bash scripts/demo.sh

# Run a split-source demo or all six demos
CUDA_VISIBLE_DEVICES=0 bash scripts/demo.sh split_fold_yaw
CUDA_VISIBLE_DEVICES=0 bash scripts/demo.sh --all
```

## Inference on Custom Videos

```bash
python scripts/infer.py \
  --checkpoint "$MOBRIDGE_WEIGHTS/mobridge.pt" \
  --motion-source inputs/motion.mp4 \
  --camera-source inputs/camera.mp4 \
  --target-image inputs/target.png \
  --target-embodiment agibot \
  --prompt "The robot reaches forward and picks up the cup as the camera pans." \
  --steps 30 --seed 42 \
  --text-cfg 1 --motion-cfg 1 --camera-cfg 1 \
  --output outputs/transfer.mp4
```

Omit `--camera-source` to drive both motion and camera from `--motion-source`, or pass `--static-camera` to hold the target viewpoint fixed. See [docs/inference.md](docs/inference.md) for all inference options and supported target embodiments.

## Two-Stage Training

MoBridge is trained in two stages on a unified five-source dataset (`egodex`, `egovid`, `agibot`, `realsource`, `galaxea_r1lite`):

| Stage | Config | Resolution & Length | Captions | Global Batch | Steps | Learning Rate |
| --- | --- | --- | --- | --- | --- | --- |
| **Stage 1** | [`configs/stage1_13x256.yaml`](configs/stage1_13x256.yaml) | 13f @ 320×256 | Off | 1024 | 10,000 | `1e-4 → 1e-6` |
| **Stage 2** | [`configs/stage2_61x480.yaml`](configs/stage2_61x480.yaml) | 61f @ 832×480 | On | 64 | 5,000 | `2e-5 → 1e-6` |

```bash
# 1. Build the 512-dim latent expert initializer once (CPU)
python scripts/prepare_expert.py --config configs/stage1_13x256.yaml

# 2. Verify training configs (CPU, no data required)
python scripts/train.py --config configs/stage1_13x256.yaml --check-config
python scripts/train.py --config configs/stage2_61x480.yaml --check-config

# 3. Stage 1: 13f @ 256p (example: 4 nodes x 8 GPUs x bs=8 x accum=4 = 1024)
NNODES=4 GPUS_PER_NODE=8 NODE_RANK=0 MASTER_ADDR=node0.example.org \
  bash scripts/train.sh --config configs/stage1_13x256.yaml --output-dir outputs/stage1_13x256

# 4. Stage 2: 61f @ 480p initialized from Stage 1 (example: 2 nodes x 8 GPUs x bs=1 x accum=4 = 64)
NNODES=2 GPUS_PER_NODE=8 NODE_RANK=0 MASTER_ADDR=node0.example.org \
  bash scripts/train.sh --config configs/stage2_61x480.yaml \
    --init-weights outputs/stage1_13x256/checkpoints/weights/step_010000.pt \
    --output-dir outputs/stage2_61x480
```

See [docs/data.md](docs/data.md) for the unified dataset format and [docs/training.md](docs/training.md) for detailed launch, text caching, and resume instructions.

## Verification

Run the CPU unit test suite:

```bash
python -m pytest -q tests
```

## Citation

If you find MoBridge useful for your research, please consider citing:

```bibtex
@article{lv2026mobridge,
  title={MoBridge: Learning Transferable Latent Actions for Cross-Embodiment World Modeling},
  author={Lv, Henglei and Deng, Bailin and Liu, Xiaoqiang and Zhou, Yan and Wan, Pengfei and Gao, Lin},
  journal={arXiv preprint},
  year={2026}
}
```

## Acknowledgements

We build upon the open-source releases of [Wan2.1 / Wan2.2](https://github.com/Wan-Video/Wan2.2), [FastWAM](https://yuantianyuan01.github.io/FastWAM/), [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio), [V-JEPA 2.1](https://github.com/facebookresearch/vjepa2), [LingBot-VLA v2](https://github.com/robbyant/lingbot-vla-v2), and [MANO](https://mano.is.tue.mpg.de/).

## License

This project is released under the [Apache License 2.0](LICENSE). Third-party code and asset attributions are listed in [NOTICE](NOTICE).
