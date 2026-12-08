# Bundled Demo Cases

Each directory contains 61-frame driving inputs (`motion.mp4`, optional `camera.mp4`), a target first frame (`target.png`), a text prompt (`prompt.txt`), and inference metadata (`case.json`).

| Case | Mode | Target Embodiment | Camera Routing | CFG (`text / motion / camera`) | Description |
| --- | --- | --- | --- | --- | --- |
| `tea_tin` | `same_source` | `egodex` | Motion video | `1.0 / 1.0 / 1.0` | Lift a tea tin from a wooden counter. |
| `release_book` | `same_source` | `realsource` | Static (`--static-camera`) | `3.0 / 3.0 / 1.0` | Open the left gripper to release a book onto the desk. |
| `adjust_garment` | `same_source` | `egovid` | Motion video | `3.0 / 3.0 / 1.0` | Adjust a folded garment on a tabletop. |
| `split_fold_yaw` | `split_source` | `egodex` | Separate `camera.mp4` | `3.0 / 1.0 / 1.5` | Bimanual folding motion combined with a yaw-left camera turn. |
| `split_counter_backward` | `split_source` | `egovid` | Separate `camera.mp4` | `3.0 / 1.0 / 1.5` | Manipulation motion combined with a backward camera pull. |
| `split_shelf_door` | `split_source` | `agibot` | Separate `camera.mp4` | `3.0 / 1.0 / 1.5` | Shelf manipulation motion combined with a lateral camera translation. |

Run any case via [`scripts/demo.sh`](../scripts/demo.sh):

```bash
# Validate all bundled inputs on CPU
bash scripts/demo.sh --all --check-inputs

# Run a single case or all cases on GPU
CUDA_VISIBLE_DEVICES=0 bash scripts/demo.sh tea_tin
CUDA_VISIBLE_DEVICES=0 bash scripts/demo.sh --all
```
