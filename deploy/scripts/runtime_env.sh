# Shared launch environment; machine-specific paths stay in ignored local config.
REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
if [[ -f "$REPO_ROOT/.local/deploy.env" ]]; then
    source "$REPO_ROOT/.local/deploy.env"
fi
DEPLOY_ENV=${DEPLOY_ENV:?Set DEPLOY_ENV in .local/deploy.env to the deployment venv directory}
source "$DEPLOY_ENV/bin/activate"
DEPLOY_PYTHON="$VIRTUAL_ENV/bin/python"

export PYTHONPATH="$REPO_ROOT/thirdparty/holosoma/src/holosoma_inference${PYTHONPATH:+:$PYTHONPATH}"
