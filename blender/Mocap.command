#!/bin/zsh
set -eu
exec "$(dirname "$0")/GhostType.command" --mocap
