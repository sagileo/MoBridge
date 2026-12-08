#!/usr/bin/env bash
# Run one or all bundled MoBridge demo cases.
# Usage:
#   bash scripts/demo.sh                         # Run default case (tea_tin) -> outputs/tea_tin.mp4 + outputs/tea_tin_comparison.mp4
#   bash scripts/demo.sh split_fold_yaw          # Run a specific case under examples/
#   bash scripts/demo.sh --all                   # Run all bundled cases
#   bash scripts/demo.sh --all --check-inputs    # Validate all case inputs on CPU
#   bash scripts/demo.sh --list                  # List available cases
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
PY="${PYTHON:-python}"

list_cases() {
  for d in examples/*/; do
    [[ -f "${d}case.json" ]] && basename "$d"
  done
}

run_case() {
  local name="$1"
  shift
  local dir="examples/$name"
  if [[ ! -f "$dir/case.json" ]]; then
    echo "Unknown demo case '$name'. Available cases:" >&2
    list_cases >&2
    exit 2
  fi
  mapfile -t meta < <("$PY" -c '
import json, sys
c = json.load(open(sys.argv[1], encoding="utf-8"))
for k in ("target_embodiment", "target_view", "steps", "seed", "text_cfg", "motion_cfg", "camera_cfg"):
    print(c[k])
print("1" if c.get("static_camera") else "0")
' "$dir/case.json")

  local cmd=(
    "$PY" scripts/infer.py
    --config configs/stage2_61x480.yaml
    --motion-source "$dir/motion.mp4"
    --target-image "$dir/target.png"
    --prompt-file "$dir/prompt.txt"
    --target-embodiment "${meta[0]}"
    --target-view "${meta[1]}"
    --steps "${meta[2]}"
    --seed "${meta[3]}"
    --text-cfg "${meta[4]}"
    --motion-cfg "${meta[5]}"
    --camera-cfg "${meta[6]}"
    --checkpoint "${MOBRIDGE_WEIGHTS:-weights}/mobridge.pt"
    --output "outputs/${name}.mp4"
  )
  if [[ -f "$dir/camera.mp4" ]]; then
    cmd+=(--camera-source "$dir/camera.mp4")
  elif [[ "${meta[7]}" == "1" ]]; then
    cmd+=(--static-camera)
  fi
  cmd+=("$@")
  echo "=== MoBridge demo: $name ==="
  "${cmd[@]}"
}

case "${1:-}" in
  --list)
    list_cases
    ;;
  --all)
    shift
    for name in $(list_cases); do
      run_case "$name" "$@"
    done
    ;;
  ""|-*)
    run_case "tea_tin" "$@"
    ;;
  *)
    name="$1"
    shift
    run_case "$name" "$@"
    ;;
esac
