#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export MUJOCO_GL=egl
export LOGURU_LEVEL="${LOGURU_LEVEL:-WARNING}"
exec "$ROOT_DIR/.venv-mjviser/bin/python" "$ROOT_DIR/scripts/deploy_student_mjviser.py" "$@"
