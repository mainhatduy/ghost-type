#!/bin/zsh
set -eu
set -o pipefail
cd "$(dirname "$0")/.."
mkdir -p .log
{
  blender="${BLENDER_BIN:-/Applications/Blender.app/Contents/MacOS/Blender}"
  if [[ ! -x .venv/bin/python ]]; then
    export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH"
    uv sync --locked
  fi
  demo=outputs/hello
  if [[ "${1:-}" == "--mocap" ]]; then
    demo=outputs/mocap
    if [[ ! -f outputs/reference/221357.npz ]]; then
      .venv/bin/python -m research.typing_motion.import_hwt 221357
    fi
    if [[ ! -f "$demo/GhostType.blend" ]]; then
      .venv/bin/python -m research.sim_v1 sample "$demo" --config configs/mocap.json
      "$blender" -b --factory-startup --python-exit-code 1 -P blender/demo.py -- "$demo/research/sample.json" "$demo"
    fi
  elif [[ ! -f outputs/hello/GhostType.blend ]]; then
    .venv/bin/python -m research.sim_v1 sample outputs/hello --config configs/hello.json
    "$blender" -b --factory-startup --python-exit-code 1 -P blender/demo.py -- outputs/hello/train/sample.json outputs/hello
  fi
  open -n -a "${blender%/Contents/MacOS/Blender}" --args "$PWD/$demo/GhostType.blend" -P "$PWD/blender/launch.py"
} 2>&1 | tee ".log/$(date +%Y%m%d-%H%M%S)-studio.log"
