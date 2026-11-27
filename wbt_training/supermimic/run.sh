#!/usr/bin/env bash
set -euo pipefail
SUPER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SUPER_DIR/../.." && pwd)"
module="train"
case "${1:-}" in
  viewer|command_viewer)
    module="tools.$1"
    shift
    ;;
esac
if [[ "$module" == "tools.viewer" || "$module" == "tools.command_viewer" ]]; then
  python_bin="$REPO_DIR/.venv-mjviser/bin/python"
else
  export ENV_NAME=embodied
  export LOGURU_LEVEL="${LOGURU_LEVEL:-WARNING}"
  export TORCHINDUCTOR_CACHE_DIR="$SUPER_DIR/work/cache/inductor"
  export TRITON_CACHE_DIR="$SUPER_DIR/work/cache/triton"
  export TORCHINDUCTOR_COMPILE_THREADS=4
  source "$REPO_DIR/scripts/source_isaacsim_setup.sh"
  python_bin="$SUPER_DIR/.venv/bin/python"
fi
cd "$REPO_DIR"
exec "$python_bin" -u -m "wbt_training.supermimic.$module" "$@"
