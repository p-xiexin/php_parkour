#!/usr/bin/env bash
set -euo pipefail

DEPLOY_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
SDK_ROOT=${SDK_ROOT:?Set SDK_ROOT to the official booster_robotics_sdk checkout}
BUILD_DIR=${BUILD_DIR:?Set BUILD_DIR to an out-of-tree build directory}
PYTHON=${PYTHON:-python}

cmake -S "$DEPLOY_ROOT/bridges" -B "$BUILD_DIR" \
    -DBOOSTER_SDK_ROOT="$SDK_ROOT" \
    -Dpybind11_DIR="$("$PYTHON" -m pybind11 --cmakedir)" \
    -DPython_EXECUTABLE="$(command -v "$PYTHON")"
cmake --build "$BUILD_DIR" -j 2
