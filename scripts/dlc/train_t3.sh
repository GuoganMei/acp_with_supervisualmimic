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
export UV_PROJECT_ENVIRONMENT="$RUN_DIR/venv"
export UV_CACHE_DIR=${UV_CACHE_DIR:-$(dirname -- "$UV_BIN")/uv-cache}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$(dirname -- "$UV_BIN")/python}
export XDG_CACHE_HOME="$RUN_DIR/cache"
export TORCHINDUCTOR_CACHE_DIR="$RUN_DIR/cache/torchinductor"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PM_LAZY_FK=1
export PYTHONPATH="$PROJECT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$PROJECT_DIR"

date -u
"$UV_BIN" --version
sha256sum uv.lock > "$RUN_DIR/uv.lock.sha256"
# Install from this snapshot's lockfile; do not use SuperMimic's virtualenv.
"$UV_BIN" sync --locked --python 3.13
PYTHON="$UV_PROJECT_ENVIRONMENT/bin/python"
"$PYTHON" - "$@" <<'PY'
import hashlib
import json
import os
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
from partymimic.robot import get_robot

motion = Path(os.environ["MOTION_DIR"])
index_path = motion.parent / "index.json"
index = json.loads(index_path.read_text())
robot = get_robot("t3_27dof")
assert index["complete"] and index["robot"] == robot.name, "Incomplete or wrong dataset"
assert index["joint_names"] == list(robot.joint_names), "Dataset joint order mismatch"
clips = sorted(motion.glob("*.npz"))
assert len(clips) == index["num_clips"] > 0, "Clip count mismatch"
expected = {row["file"] for row in index["clips"]}
assert expected == {str(p.relative_to(motion.parent)) for p in clips}, "Clip list mismatch"
index_sha256 = hashlib.sha256(index_path.read_bytes()).hexdigest()
if os.environ.get("MOTION_INDEX_SHA256"):
    assert index_sha256 == os.environ["MOTION_INDEX_SHA256"], "Dataset manifest changed"
terrain_info = {}
if "--terrain" in sys.argv[1:]:
    # Explicit terrain must exist before train.py; otherwise it would infer terrain
    # and could move clips out of a shared, reusable dataset.
    terrain_path = motion / "terrain.json"
    assert terrain_path.is_file(), "Explicit terrain.json is required for DLC --terrain"
    terrain_sha256 = hashlib.sha256(terrain_path.read_bytes()).hexdigest()
    assert terrain_sha256 == index["terrain_sha256"], "Terrain checksum mismatch"
    boxes = json.loads(terrain_path.read_text())
    assert set(boxes) == {p.stem for p in clips}, "Terrain/clip name mismatch"
    for name, row in boxes.items():
        b = np.asarray(row, dtype=float).reshape(-1, 7)
        assert len(b) <= 16 and np.isfinite(b).all(), f"Invalid terrain: {name}"
        assert (b[:, 3:6] > 0).all(), f"Nonpositive terrain size: {name}"
    assert not any(row.get("quality_status") == "error" or row.get("source_quality_status") == "error"
                   for row in index["clips"]), "Error motion in terrain dataset"
    terrain_info = dict(terrain=True, terrain_sha256=terrain_sha256,
                        terrain_clips=sum(bool(row) for row in boxes.values()))
if "--soma_dir" in sys.argv:
    soma = Path(sys.argv[sys.argv.index("--soma_dir") + 1])
    raw = (soma.parent / "index.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == os.environ["SOMA_INDEX_SHA256"], "SOMA manifest changed"
    si = json.loads(raw)
    assert si["complete"] and all(si[k] == index[k] for k in ("robot", "joint_names", "fps", "quaternion_order"))
    files = {str(p.relative_to(soma.parent)) for p in soma.glob("*.npz")}
    assert len(files) == si["num_clips"] > 0 and files == {row["file"] for row in si["clips"]}
    terrain_info.update(soma_dir=str(soma), soma_clips=len(files), soma_sha256=digest)
with np.load(clips[0], allow_pickle=False) as clip:
    assert clip["joint_names"].tolist() == list(robot.joint_names)
    assert float(clip["fps"].item()) == 50.0
    q = clip["joint_pos"]
    assert q.ndim == 2 and q.shape[1] == 27 and q.shape[0] >= 2
    assert clip["body_pos_w"].shape == (len(q), 1, 3)
    assert clip["body_quat_w"].shape == (len(q), 1, 4)
    assert all(np.isfinite(clip[k]).all() for k in ("joint_pos", "body_pos_w", "body_quat_w"))
assert torch.cuda.is_available(), "CUDA is unavailable in this DLC container"
assert torch.cuda.is_bf16_supported(), "Default training requires BF16 support"
torch.ones(1, device="cuda").add_(1)
torch.cuda.synchronize()
info = dict(robot=robot.name, motion_dir=str(motion), num_clips=len(clips),
            index_sha256=index_sha256,
            torch=torch.__version__, cuda=torch.version.cuda, mujoco=mujoco.__version__,
            gpu=torch.cuda.get_device_name(0), gpu_count=torch.cuda.device_count(), **terrain_info)
(Path(os.environ["RUN_DIR"]) / "preflight.json").write_text(json.dumps(info, indent=2))
print(json.dumps(info, indent=2), flush=True)
PY

# Invoke Python directly so its failure is returned to DLC.
"$PYTHON" -u -m partymimic.train \
  --robot t3_27dof --motion_dir "$MOTION_DIR" --log_dir "$RUN_DIR/train" \
  --seed 0 --num_envs 4096 --iterations 12000 \
  --interface joint --ref_enc mlp --ckpt_every 2000 --log_every 50 "$@"
