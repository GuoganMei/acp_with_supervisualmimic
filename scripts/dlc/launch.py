"""Validate the snapshot, configure GPU caches and run training in the same interpreter."""
import hashlib
import re
import runpy
import tempfile
import time
import json
import os
import sys
from pathlib import Path

START = time.monotonic()

import numpy as np
import torch

def kernel_paths(runtime, env_key, gpu, capability, torch_version, cuda):
    model = re.sub(r"[^A-Za-z0-9_.-]", "_", gpu)
    arch = f"{model}-sm{capability[0]}{capability[1]}"
    directory = Path(runtime)/"kernels"/arch/f"torch{torch_version}-cuda{cuda}-{env_key}"
    return {key: str(directory/name) for key, name in (
        ("TORCHINDUCTOR_CACHE_DIR", "torchinductor"), ("TRITON_CACHE_DIR", "torchinductor/triton/0"),
        ("WARP_CACHE_PATH", "warp"), ("CUDA_CACHE_PATH", "cuda"), ("TORCH_EXTENSIONS_DIR", "extensions"))}


def isolate_builds(paths, directory):
    # Inductor publishes these graph entries with write_atomic; generated C++,
    # Triton unpacking, extension locks and scratch files must stay process-local.
    shared = Path(paths["TORCHINDUCTOR_CACHE_DIR"])
    local = Path(directory)/"torchinductor"
    local.mkdir(parents=True)
    for name in ("fxgraph", "aotautograd"):
        target = shared/name
        target.mkdir(parents=True, exist_ok=True)
        (local/name).symlink_to(target.resolve(), target_is_directory=True)
    return {**paths, "TORCHINDUCTOR_CACHE_DIR": str(local),
            "TRITON_CACHE_DIR": str(local/"triton/0"),
            "TORCH_EXTENSIONS_DIR": str(local/"extensions")}


def main(work):
    assert torch.cuda.is_available(), "CUDA is unavailable in this DLC container"
    paths = kernel_paths(os.environ["PM_RUNTIME"], os.environ["PM_ENV_KEY"],
                         torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0),
                         torch.__version__, torch.version.cuda)
    graph_store = paths["TORCHINDUCTOR_CACHE_DIR"]
    paths = isolate_builds(paths, work)
    print("Shared FX/AOT graph store:", graph_store, flush=True)
    for path in paths.values():
        Path(path).mkdir(parents=True, exist_ok=True)
    os.environ.update(paths)
    print("Compiler caches:", paths, flush=True)
    import mujoco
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
    assert torch.cuda.is_bf16_supported(), "Default training requires BF16 support"
    torch.ones(1, device="cuda").add_(1)
    torch.cuda.synchronize()
    info = dict(graph_store=graph_store, env_key=os.environ["PM_ENV_KEY"], caches=paths, robot=robot.name, motion_dir=str(motion), num_clips=len(clips),
                index_sha256=index_sha256,
                torch=torch.__version__, cuda=torch.version.cuda, mujoco=mujoco.__version__,
                gpu=torch.cuda.get_device_name(0), gpu_count=torch.cuda.device_count(), **terrain_info)
    (Path(os.environ["RUN_DIR"]) / "preflight.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2), flush=True)
    print(f"Preflight complete after {time.monotonic()-START:.1f}s", flush=True)
    runpy.run_module("partymimic.train", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="pm-build-", dir="/tmp", ignore_cleanup_errors=True) as directory:
        main(directory)
