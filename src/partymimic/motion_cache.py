"""Immutable lazy-FK motion tensors, shared only across identical published manifests."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch


def cache_path(root, manifest, joints, fmt):
    h = hashlib.sha256(manifest)
    for name in ("motion_cache.py", "motion.py", "mm_format.py", "rotations.py"):
        h.update(Path(__file__).with_name(name).read_bytes())
    h.update(json.dumps([list(joints), fmt, torch.__version__, np.__version__]).encode())
    return Path(root)/(h.hexdigest()+".pt")


def cached_library(cls, files, kin, device, loader, fmt, root):
    from .motion import _LazyBodies, mv3

    start = time.monotonic()
    directory = Path(files[0]).parent
    raw = (directory.parent/"index.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != os.environ["MOTION_INDEX_SHA256"]:
        raise ValueError("Motion manifest changed")
    info = json.loads(raw)
    ordered = sorted(info["clips"], key=lambda x: x["file"])
    if [Path(f).name for f in files] != [Path(r["file"]).name for r in ordered]:
        raise ValueError("Motion cache requires the full sorted dataset")
    dest = cache_path(root, raw, kin.joint_names, fmt)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        with dest.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not dest.exists():
                print(f"Building motion cache {dest}", flush=True)
                lib = cls(files, kin, "cpu", loader, fmt)
                assert lib.lazy_fk
                state = {k: v for k, v in vars(lib).items() if isinstance(v, (torch.Tensor, int, str, list))}
                # Derived on the destination device so CPU prewarming cannot change observations.
                for k in ("root_v_local", "root_w_local", "root_gz"):
                    del state[k]
                with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
                    try:
                        torch.save(state, tmp)
                        tmp.close()
                        os.replace(tmp.name, dest)
                    finally:
                        Path(tmp.name).unlink(missing_ok=True)
                del state, lib
    state = torch.load(dest, weights_only=True, map_location="cpu", mmap=True)
    lib = cls.__new__(cls)
    for k, v in state.items():
        setattr(lib, k, v.to(device) if isinstance(v, torch.Tensor) else v)
    lib.device, lib.kin = device, kin
    lib.body_p, lib.body_R, lib.body_v, lib.body_w = (_LazyBodies(lib, k) for k in range(4))
    Rt = lib.root_R.transpose(-1, -2)
    lib.root_v_local, lib.root_w_local = mv3(Rt, lib.root_v), mv3(Rt, lib.root_w)
    lib.root_gz = lib.root_R[:, 2, 2]
    print(f"Motion cache loaded {dest} in {time.monotonic()-start:.1f}s: "
          f"{lib.mm_clips} MM + {len(files)-lib.mm_clips} ordinary clips, {lib.num_bins} bins", flush=True)
    return lib
