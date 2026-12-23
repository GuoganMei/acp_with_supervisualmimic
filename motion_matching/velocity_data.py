"""Offline T3 flat-ground clips, driven by explicit body-frame velocity commands."""

import argparse
import json
import platform
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from audit_flat import planar_motion
from flat import replay
from generate import (
    FPS,
    HERE,
    MJCF,
    SDK,
    atomic_json,
    joint_order,
    model_metadata,
    sha256,
    unpack_poses,
    write_clip,
)
from t3_h5_to_npz import verify_clip

# Include the normal stick range as well as faster commands supported by the motion library.
AXES = ("vx_m_s", "vy_m_s", "wz_rad_s")
LIMITS = ((-1.5, 2.0), (-1.0, 1.0), (-1.5, 1.5))
PACKAGE = "mmrp-647c298a051715df"


def session(seed, index, frames):
    """Stratified holds plus continuous changes, stops, turns and reversals at 50 Hz."""
    rng = np.random.default_rng([seed, index])
    u = np.zeros((frames, 3), dtype=np.float32)
    t = int(rng.integers(30, 100))
    end = frames - 75
    # Cycle the first segment through a signed sweep to guarantee coverage even at the extremes.
    sweep = [
        *(
            (vx, 0, 0)
            for vx in (-1.5, -1.2, -0.9, -0.6, -0.35, -0.2, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0, 1.2, 1.5, 1.75, 2.0)
        ),
        *((0, vy, 0) for vy in (-1.0, -0.8, -0.6, -0.4, -0.2, 0.2, 0.4, 0.6, 0.8, 1.0)),
        *((0, 0, wz) for wz in (-0.55, -0.35, -0.2, 0.2, 0.35, 0.55)),
        *((0.9, 0, wz) for wz in (-1.5, -1.0, -0.5, 0.5, 1.0, 1.5)),
    ]
    first = True
    while t < end:
        duration = int(rng.integers(55, 196))
        if first:
            target = sweep[index % len(sweep)]
            duration = 170
            first = False
        else:
            kind = rng.choice(
                ["stop", "straight", "side", "pivot", "arc", "diagonal", "combined"],
                p=[0.13, 0.27, 0.12, 0.10, 0.20, 0.09, 0.09],
            )
            vx = rng.uniform(0.18, 2.0) if rng.random() < 0.70 else -rng.uniform(0.18, 1.5)
            vy = rng.choice([-1, 1]) * rng.uniform(0.15, 1.0)
            wz = rng.choice([-1, 1]) * rng.uniform(0.10, 1.5 if rng.random() < 0.3 else 0.75)
            target = {
                "stop": (0, 0, 0),
                "straight": (vx, 0, 0),
                "side": (0, vy, 0),
                "pivot": (0, 0, rng.choice([-1, 1]) * rng.uniform(0.07, 0.55)),
                "arc": (vx, 0, wz),
                "diagonal": (0.8 * vx, 0.75 * vy, 0),
                "combined": (0.75 * vx, 0.7 * vy, wz),
            }[kind]
        stop = min(t + duration, end)
        ramp = 1 if rng.random() < 0.35 else int(rng.integers(4, 30))
        frac = np.minimum(1.0, np.arange(1, stop - t + 1)[:, None] / ramp)
        u[t:stop] = (1 - frac) * u[t - 1] + frac * np.asarray(target)
        t = stop
    return u


def generate_batch(binary, out, names, indices, seed, frames):
    package = SDK / "runtime_packages" / PACKAGE
    with subprocess.Popen([binary, package, "--velocity"], stdin=-1, stdout=-1) as proc:
        order = joint_order(proc.stdout.readline().decode().split(), names)
        for i in indices:
            command = session(seed, i, frames)
            rows = replay(proc, command, velocity=True)
            # Assert the command returned by the C++ step at t is exactly what we save at t.
            np.testing.assert_array_equal(rows[:, -7:-4], command)
            pos, quat, joints, _ = unpack_poses(rows[:, :-7], order)
            record, _, _ = write_clip(
                out, "mm", names, (f"velocity_{i:05d}", pos, quat, joints), velocity_command=command
            )
            atomic_json(out / "records" / f"{i:05d}.json", dict(record, index=i))
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"MM process exited with {proc.returncode}")


def audit(out, records, names, seed, frames):
    """Check each stored command against its independent seed replay and report achieved speeds separately."""
    hist = np.zeros((3, 14), dtype=int)
    observed = []
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    idle, peak_step = 0, 0.0
    for i, row in enumerate(records):
        if row["index"] != i or row["frames"] != frames:
            raise ValueError(f"Bad record {i}")
        verify_clip(out, row, names, arrays=True)
        with np.load(out / row["file"], allow_pickle=False) as clip:
            command = clip["velocity_command"]
            np.testing.assert_array_equal(command, session(seed, i, frames))
            pos = clip["body_pos_w"][:, 0]
            observed.append(np.stack(planar_motion(pos, clip["body_quat_w"][:, 0]), axis=-1))
            peak_step = max(peak_step, float(np.linalg.norm(np.diff(pos, axis=0), axis=1).max()))
        low = np.minimum(low, command.min(0))
        high = np.maximum(high, command.max(0))
        idle += int((command == 0).all(1).sum())
        for k, bounds in enumerate(LIMITS):
            hist[k] += np.histogram(command[:, k], bins=hist.shape[1], range=bounds)[0]
    if not (hist.sum(1) == len(records) * frames).all():
        raise ValueError("Command out of bounds")
    return {
        "command_min": low.tolist(),
        "command_max": high.tolist(),
        "histogram": hist.tolist(),
        "idle_frames": idle,
        "peak_step_m": peak_step,
        "measured_p01_p50_p99": np.quantile(np.concatenate(observed), [0.01, 0.5, 0.99], axis=0).tolist(),
    }


def generate(out, clips, seconds, workers, seed):
    if min(workers, clips) < 1 or seconds < 8 or seed < 0:
        raise ValueError("Require positive workers and clips, seconds >= 8 and seed >= 0")
    out.mkdir(parents=True, exist_ok=False)
    (out / "clips").mkdir()
    (out / "records").mkdir()
    names, root = model_metadata(MJCF)
    frames = int(seconds * FPS)
    lib = SDK / "lib" / f"{platform.machine()}-linux-gnu" / "libmmr_core.a"
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "rollout"
        subprocess.run(
            ["g++", "-std=c++17", "-O2", "-I", SDK / "include", HERE / "rollout.cpp", lib, "-pthread", "-o", binary],
            check=True,
        )
        with ThreadPoolExecutor(workers) as pool:
            tasks = [
                pool.submit(generate_batch, binary, out, names, range(i, clips, workers), seed, frames)
                for i in range(min(clips, workers))
            ]
            for task in tasks:
                task.result()
    records = [json.loads((out / "records" / f"{i:05d}.json").read_text()) for i in range(clips)]
    coverage = audit(out, records, names, seed, frames)
    meta = {
        "version": 1,
        "complete": True,
        "robot": "t3_27dof",
        "fps": FPS,
        "joint_names": names,
        "root_body_name": root,
        "quaternion_order": "wxyz",
        "position_unit": "meters",
        "joint_angle_unit": "radians",
        "mjcf_sha256": sha256(MJCF),
        "motion_format": "ordinary",
        "sdk": (SDK / "VERSION").read_text().strip(),
        "package": PACKAGE,
        "seed": seed,
        "velocity_command": {
            "axes": AXES,
            "limits": LIMITS,
            "frame": "root_yaw",
            "mode": 0,
            "source": "mmr_control.cmd",
        },
        "num_clips": clips,
        "total_frames": frames * clips,
        "hours": frames * clips / FPS / 3600,
        "coverage": coverage,
        "bytes": sum(r["bytes"] for r in records),
        "clips": records,
    }
    atomic_json(out / "index.json", meta)
    print(f"{clips} clips, {frames * clips} frames, {meta['hours']:.2f} hours", json.dumps(coverage), flush=True)
    print("index.json SHA256", sha256(out / "index.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clips", type=int, default=640)
    parser.add_argument("--seconds", type=int, default=36)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261216)
    generate(**vars(parser.parse_args()))
