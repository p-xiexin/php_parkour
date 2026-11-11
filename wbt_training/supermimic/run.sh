#!/usr/bin/env bash
set -euo pipefail
SUPER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SUPER_DIR/../.." && pwd)"
export ENV_NAME=embodied
export LOGURU_LEVEL="${LOGURU_LEVEL:-WARNING}"
export TORCHINDUCTOR_CACHE_DIR="$SUPER_DIR/work/cache/inductor"
export TRITON_CACHE_DIR="$SUPER_DIR/work/cache/triton"
export TORCHINDUCTOR_COMPILE_THREADS=4
source "$REPO_DIR/scripts/source_isaacsim_setup.sh"
cd "$REPO_DIR"
module="train"
case "${1:-}" in
  audit|evaluate|check_teacher|benchmark)
    module="tools.$1"
    shift
    ;;
esac
python_bin="$SUPER_DIR/.venv/bin/python"
if [[ "$module" == "tools.evaluate" ]]; then
  for argument in "$@"; do
    if [[ "$argument" == "--visualize" ]]; then
      python_bin="$REPO_DIR/.venv-mjviser/bin/python"
      if [[ ! -x "$python_bin" ]]; then
        echo "mjviser visualization requires the existing .venv-mjviser environment" >&2
        exit 1
      fi
      break
    fi
  done
fi
exec "$python_bin" -u -m "wbt_training.supermimic.$module" "$@"
