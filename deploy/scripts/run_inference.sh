#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime_env.sh"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/thirdparty/booster_deploy${PYTHONPATH:+:$PYTHONPATH}"
cd "$REPO_ROOT"
exec "$DEPLOY_PYTHON" -m deploy.inference.run "$@"
