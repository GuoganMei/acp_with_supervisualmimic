"""Synthesize irregular handheld pad sessions and replay through the native WBC runtime."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import platform
import subprocess
import tempfile
import time

import numpy as np

from generate import FORMATS, MM_VERSIONS, unpack_poses, HERE, SDK, MJCF, FPS, atomic_json, joint_order, model_metadata, sha256, write_clip
from standing import collect
from random_pad import session, validate


def replay(proc, pad, windows=False, *, velocity=False):
    pad = np.ascontiguousarray(pad, dtype=np.float64)
    columns = 3 if velocity else 7
    if pad.shape != (len(pad), columns) or not len(pad) or not np.isfinite(pad).all():
        raise ValueError(f"Expected nonempty finite inputs[T,{columns}]")
    width = 34 * (12 if windows else 1) + 7
    proc.stdin.write(f"-{len(pad)}\n".encode() + pad.tobytes())
    proc.stdin.flush()
    raw = proc.stdout.read(len(pad)*width*8)
    if len(raw) != len(pad)*width*8:
        raise RuntimeError("Incomplete mm_core rollout")
    return np.frombuffer(raw, dtype=np.float64).reshape(-1, width)


def batch(cfg, dst, binary, names, indices, source):
    windows = cfg["motion_format"] == "motion_matching"
    package = SDK / "runtime_packages" / cfg["package"]
    with subprocess.Popen([binary, package] + (["--windows"] if windows else []), stdin=-1, stdout=-1) as proc:
        order = joint_order(proc.stdout.readline().decode().split(), names)
        for i in indices:
            stand = cfg.get("standing_only", False)
            label = f"stand_{i:05d}" if stand else f"flat_{i:05d}"
            details = {}
            if source:
                original = json.loads((source/"records"/f"{label}.json").read_text())
                events = original["events"]
                with np.load(source/original["input"]) as inputs:
                    pad = np.vstack((inputs["warmup"], inputs["pad"])) if stand else inputs["pad"]
                details = original.get("standing", {})
                data = replay(proc, pad, windows)[details.get("discarded", 0):]
            elif stand:
                pad, data, details = collect(cfg, i, FPS, lambda u: replay(proc, u, windows))
                events = [[0, len(data), "idle"]]
            else:
                pad, events = session(cfg, i)
                data = replay(proc, pad, windows)
            control = data[:, -7:]
            pos, q, joints, future = unpack_poses(data[:, :-7], order)
            record, _, _ = write_clip(dst, "zz_mm" if stand else "mm", names, (label, pos, q, joints),
                                      mm_future=future, mm_precision=cfg["mm_precision"])
            if source:
                with np.load(source/original["file"]) as old, np.load(dst/record["file"]) as new:
                    for key in ("joint_names", "fps", "body_pos_w", "body_quat_w", "joint_pos"):
                        np.testing.assert_array_equal(old[key], new[key], err_msg=f"Replay mismatch: {label}/{key}")
            if stand:
                record["standing"] = details
            np.savez(dst/"inputs"/f"{label}.npz", pad=pad[details.get("discarded", 0):],
                     control=control, **({"warmup": pad[:details["discarded"]]} if stand else {}))
            record.update(input=f"inputs/{label}.npz", events=events, index=i)
            atomic_json(dst/"records"/f"{label}.json", record)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(proc.returncode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--config", type=Path)
    inputs.add_argument("--replay-from", type=Path, help="Use an existing flat dataset's saved pad samples")
    parser.add_argument("--mm-precision", choices=MM_VERSIONS)
    parser.add_argument("--motion-format", choices=FORMATS)
    parser.add_argument("--standing", action="store_true", help="Generate isolated settled idle clips")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--clips", type=int, help="Override clip count (first N for replay)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = args.replay_from
    config = source/"config.json" if source else args.config or HERE/"flat.json"
    cfg = json.loads(config.read_text())
    if args.standing:
        if source:
            parser.error("Replay reads the standing flag from its source")
        cfg.update({k: cfg["standing"][k] for k in ("clips", "seconds", "seed")})
        cfg.update(standing_only=True, motion_format="motion_matching")
    if args.workers is not None:
        cfg["workers"] = args.workers
    if args.clips is not None:
        if source and args.clips > cfg["clips"]:
            parser.error("Not enough clips for replay")
        cfg["clips"] = args.clips
    cfg["motion_format"] = args.motion_format or cfg.get("motion_format", "ordinary")
    if cfg["motion_format"] not in FORMATS:
        parser.error(f"Expected motion_format in {FORMATS}")
    cfg["mm_precision"] = args.mm_precision or cfg.get("mm_precision", "mixed")
    if cfg["mm_precision"] not in MM_VERSIONS:
        parser.error(f"Expected mm_precision in {tuple(MM_VERSIONS)}")
    dst = args.out.resolve()
    names, root = model_metadata(MJCF)
    count, workers = cfg["clips"], cfg["workers"]
    validate(cfg)
    dst.mkdir(parents=True, exist_ok=False)
    for sub in ("clips", "inputs", "records"):
        (dst/sub).mkdir()
    atomic_json(dst/"config.json", cfg)
    start = time.monotonic()
    lib = SDK/"lib"/f"{platform.machine()}-linux-gnu"/"libmmr_core.a"
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp)/"rollout"
        subprocess.run(["g++", "-std=c++17", "-O2", "-I", SDK/"include", HERE/"rollout.cpp",
                        lib, "-pthread", "-o", binary], check=True)
        with ThreadPoolExecutor(workers) as pool:
            tasks = [pool.submit(batch, cfg, dst, binary, names, range(i, count, workers), source)
                     for i in range(min(count, workers))]
            for task in tasks:
                task.result()
    clips = [json.loads(p.read_text()) for p in sorted((dst/"records").glob("*.json"))]
    if len(clips) != count:
        raise RuntimeError("Missing clip records")
    frames = sum(c["frames"] for c in clips)
    atomic_json(dst/"index.json", dict(version=1, complete=True, robot="t3_27dof", fps=FPS,
                joint_names=names, root_body_name=root, quaternion_order="wxyz", position_unit="meters",
                motion_format=cfg["motion_format"], joint_angle_unit="radians", mjcf_sha256=sha256(MJCF), config=cfg,
                sdk=(SDK/"VERSION").read_text().strip(), num_clips=count, total_frames=frames,
                hours=frames/FPS/3600, bytes=sum(c["bytes"] for c in clips), clips=clips))
    print(count, frames, time.monotonic()-start)


if __name__ == "__main__":
    main()
