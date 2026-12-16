#!/usr/bin/env bash
# DLC entry point. RUN_DIR is a new, persistent directory for this job.
set -Eeuo pipefail

PROJECT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
: "${RUN_DIR:?Set RUN_DIR to the absolute output directory for this DLC job}"
[[ "$RUN_DIR" = /* ]] || { echo 'RUN_DIR must be absolute' >&2; exit 1; }
mkdir -p "$RUN_DIR"
# A platform retry must not overwrite an existing run. Resume with a new RUN_DIR.
(set -o noclobber; : > "$RUN_DIR/started") || {
  echo "Already started: $RUN_DIR; choose a new run directory" >&2
  exit 1
}
exec > >(tee -a "$RUN_DIR/stdout.log") 2>&1
trap 'status=$?; printf "%s\n" "$status" > "$RUN_DIR/exit_code"' EXIT

UV_BIN=${UV_BIN:-/mnt/data/make/partymimic/runtime/uv}
MOTION_DIR=${MOTION_DIR:-/mnt/data/mgg/project_2026/partymimic_data/T3_27/soma_0.6_npz_v1/clips}
[[ -x "$UV_BIN" ]] || { echo "Missing uv executable: $UV_BIN"; exit 1; }
[[ -d "$MOTION_DIR" ]] || { echo "Missing dataset mount: $MOTION_DIR"; exit 1; }
export MOTION_DIR RUN_DIR
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PM_LAZY_FK=1
cd "$PROJECT_DIR"
date -u
export PM_JOB_START=$(date +%s)
export TORCHINDUCTOR_FX_GRAPH_CACHE=1 TORCHINDUCTOR_AUTOGRAD_CACHE=1
sha256sum uv.lock > "$RUN_DIR/uv.lock.sha256"
source "$PROJECT_DIR/scripts/dlc/shared_env.sh"
export XDG_CACHE_HOME="$PM_RUNTIME/env-cache/$PM_ENV_KEY"
export PM_MOTION_CACHE="${PM_MOTION_CACHE-$PM_RUNTIME/motion}"
echo "Environment ready after ${SECONDS}s"
"$PYTHON" -u scripts/dlc/launch.py \
  --robot t3_27dof --motion_dir "$MOTION_DIR" --log_dir "$RUN_DIR/train" \
  --seed 0 --num_envs 4096 --iterations 12000 \
  --interface joint --ref_enc mlp --ckpt_every 2000 --log_every 50 "$@"
