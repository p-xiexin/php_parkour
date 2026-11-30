#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime_env.sh"
BRIDGE_BUILD=${BRIDGE_BUILD:?Set BRIDGE_BUILD to the SDK transport build directory}
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/thirdparty/booster_deploy:$BRIDGE_BUILD${PYTHONPATH:+:$PYTHONPATH}"
cd "$REPO_ROOT"
exec "$DEPLOY_PYTHON" -m deploy.web.run "$@"
