#!/usr/bin/env bash
# Source after changing to the job snapshot. Never install the editable project here.
: "${UV_BIN:?}" "${RUN_DIR:?}"
export UV_CACHE_DIR=${UV_CACHE_DIR:-$(dirname "$UV_BIN")/uv-cache}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$(dirname "$UV_BIN")/python}
export PM_RUNTIME=${PM_RUNTIME:-$(dirname "$UV_BIN")/partymimic}
export PM_ENV_KEY
PM_ENV_KEY=$( { sha256sum uv.lock pyproject.toml; uname -sm; "$UV_BIN" --version; echo 'cpython-3.13 deps-only-v1'; } | sha256sum | cut -c1-32)
export UV_PROJECT_ENVIRONMENT="$PM_RUNTIME/envs/$PM_ENV_KEY"
PYTHON="$UV_PROJECT_ENVIRONMENT/bin/python"
mkdir -p "$PM_RUNTIME/envs" "$PM_RUNTIME/locks"
if [[ ! -x "$PYTHON" || ! -f "$UV_PROJECT_ENVIRONMENT/.ready" ]]; then
  (
    flock -w 1800 9
    if [[ ! -x "$PYTHON" || ! -f "$UV_PROJECT_ENVIRONMENT/.ready" ]]; then
      echo "Building shared environment $PM_ENV_KEY"
      "$UV_BIN" sync --locked --no-install-project --python 3.13
      "$PYTHON" -c 'import torch, mujoco, numpy, triton, warp; print(torch.__version__, torch.version.cuda, triton.__version__, warp.__version__)' > "$UV_PROJECT_ENVIRONMENT/.versions"
      touch "$UV_PROJECT_ENVIRONMENT/.ready"
    fi
  ) 9>"$PM_RUNTIME/locks/env-$PM_ENV_KEY.lock"
fi
echo "Shared environment $UV_PROJECT_ENVIRONMENT ($(cat "$UV_PROJECT_ENVIRONMENT/.versions"))"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1
