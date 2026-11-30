#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
DEPLOY_ENV=${DEPLOY_ENV:?Set DEPLOY_ENV to a dedicated Python environment directory}
SDK_ROOT=${SDK_ROOT:?Set SDK_ROOT to official booster_robotics_sdk b002d9ecd261edc9ed6f98e3da4320694b8a474c}
BOOSTER_ASSETS_ROOT=${BOOSTER_ASSETS_ROOT:?Set BOOSTER_ASSETS_ROOT to the official booster_assets checkout}
BUILD_DIR=${BUILD_DIR:?Set BUILD_DIR to the SDK bridge build directory}

python3 -m venv --system-site-packages "$DEPLOY_ENV"
"$DEPLOY_ENV/bin/python" -m pip install -r "$REPO_ROOT/deploy/requirements.txt" \
    -e "$REPO_ROOT/thirdparty/holosoma/src/holosoma_inference" \
    -e "$BOOSTER_ASSETS_ROOT"
SDK_ROOT="$SDK_ROOT" BUILD_DIR="$BUILD_DIR" PYTHON="$DEPLOY_ENV/bin/python" \
    bash "$REPO_ROOT/deploy/scripts/build_bridge.sh"
