"""Matched stair A/B datasets. F11 uses only forward joystick input and the flight's height map."""

import argparse
import json
import math
import platform
import shutil
import struct
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from generate import HERE, atomic_json, joint_order, sha256, unpack_poses, write_clip

SDK = HERE / "lib/mm_perception"
PACKAGE = "mmrs-f6c989aec05aa1f7"


def pad_for(index, attempt, rng):
    # F11 maps the left-stick range to ~0.32..0.50 m/s, LT extends it up to 1.50.
    band = (index + 5 * attempt) % 12
    if band < 5:
        ly, lt = 0.2 + 0.16 * (band + rng.random()), 0.0
    else:
        ly, lt = 1.0, (band - 5 + rng.random()) / 7
    return (0.0, ly, 0.0, 0.0, lt, 0.0, 0.0)


def local_flight(boxes, approach):
    """Rigidly rotate the original axis-aligned staircase so local +X points uphill."""
    b = np.asarray(boxes, dtype=float)
    b = b[np.argsort(b[:, 2] + b[:, 5])]
    delta = b[-1, :2] - b[0, :2]
    k = int(np.argmax(abs(delta)))
    if abs(delta[1 - k]) > 1.0e-4 or np.any(abs(b[:, 6]) > 1.0e-5) or abs(delta[k]) < 0.1:
        raise ValueError("Expected an axis-aligned flight")
    fwd = np.zeros(2)
    fwd[k] = np.sign(delta[k])
    basis = np.array([fwd, [-fwd[1], fwd[0]]])
    origin = b[0, :2] - (b[0, 3 + k] + approach) * fwd
    xy = (b[:, :2] - origin) @ basis.T
    local = np.column_stack((xy, b[:, 2], b[:, 3 + k], b[:, 4 - k], b[:, 5]))
    return local, basis, origin


def height_packet(boxes, center):
    """Same 4 cm cell centres, refresh threshold and wire layout as play_world.World.frame."""
    res = 0.04
    ox, oy = np.floor(center / res + 0.5) * res - 100 * res
    u = (np.arange(200) + 0.5) * res
    grid = np.zeros((200, 200), dtype="=f4")
    for x, y, z, hx, hy, hz in boxes:
        cols = (ox + u >= x - hx) & (ox + u < x + hx)
        rows = abs(oy + u - y) <= hy
        region = np.ix_(rows, cols)
        grid[region] = np.maximum(grid[region], z + hz)
    return b"-2\n" + struct.pack("=5d", *center, ox, oy, res) + grid.tobytes()


def ascent(proc, boxes, pad, finish):
    if not 0 < pad[1] <= 1 or not 0 <= pad[4] <= 1 or any(pad[i] for i in (0, 2, 3, 5, 6)):
        raise ValueError("Only positive forward stick with optional LT is allowed")
    tick = b"-1\n" + struct.pack("=7d", *pad) + bytes(33 * 8)
    anchor, center = None, np.zeros(2)
    proc.stdin.write(b"0\n")
    frames = []
    top = boxes[-1, 2] + boxes[-1, 5]
    width = boxes[:, 4].min()
    for _ in range(1150):
        if anchor is None or np.linalg.norm(center - anchor) >= 0.5:
            proc.stdin.write(height_packet(boxes, center))
            anchor = center.copy()
        proc.stdin.write(tick)
        proc.stdin.flush()
        row = np.frombuffer(proc.stdout.read(46 * 8), dtype="=f8")
        if len(row) != 46:
            raise RuntimeError("Incomplete F11 telemetry")
        center = row[-2:] if np.isfinite(row[-2:]).all() else row[-4:-2]
        frames.append(row[:37])
        if abs(row[1]) > min(0.38, width - 0.08):
            return None
        if row[0] >= finish:
            break
    a = np.array(frames)
    if (
        len(a) < 100
        or a[-1, 0] < finish
        or abs(a[-1, 2] - top - 0.82) > 0.10
        or np.linalg.norm(np.diff(a[:, :3], axis=0), axis=-1).max() > 0.085
        or not np.isfinite(a).all()
    ):
        return None
    # Require actual progress over the steps. Reject detours and floating/fallen references.
    ground = np.zeros(len(a))
    for x, y, z, hx, hy, hz in boxes:
        on = (a[:, 0] >= x - hx) & (a[:, 0] < x + hx) & (abs(a[:, 1] - y) <= hy)
        ground[on] = np.maximum(ground[on], z + hz)
    if np.any(abs(a[:, 2] - ground - 0.82) > 0.32):
        return None
    if np.any(a[:, 35:] != 0) or (a[:, 34] < 0).any() or a[:, 34].max() < 0.25:
        raise ValueError("Unexpected steering, reverse or idle command")
    return a


def world_pose(frames, order, basis, origin):
    pos, q, joints, _ = unpack_poses(frames[:, :34], order)
    pos[:, :2] = pos[:, :2] @ basis + origin
    yaw = math.atan2(basis[0, 1], basis[0, 0]) / 2
    c, s = math.cos(yaw), math.sin(yaw)
    w, x, y, z = q.T
    return (
        pos,
        np.column_stack((c * w - s * z, c * x - s * y, s * x + c * y, c * z + s * w)),
        joints,
    )


def batch(binary, out, names, rows, geometry, indices, seed, attempts):
    result = []
    with subprocess.Popen([binary, SDK / "runtime_packages" / PACKAGE, "--live"], stdin=-1, stdout=-1) as proc:
        order = joint_order(proc.stdout.readline().decode().split(), names)
        for i in indices:
            row = rows[i]
            boxes = geometry[Path(row["file"]).stem]
            for j in range(attempts):
                rng = np.random.default_rng([seed, i, j])
                pad = pad_for(i, j, rng)
                approach = rng.uniform(1.20, 2.65)
                local, basis, origin = local_flight(boxes, approach)
                finish = local[-1, 0] - local[-1, 3] + min(1.8 * local[-1, 3], rng.uniform(0.95, 1.75))
                frames = ascent(proc, local, pad, finish)
                if frames is None:
                    continue
                pose = world_pose(frames, order, basis, origin)
                cmd = frames[:, 34:].astype(np.float32)
                rec, _, _ = write_clip(
                    out,
                    "stairs_up",
                    names,
                    (f"f11_{i:05d}", *pose),
                    velocity_command=cmd,
                )
                with np.load(out / rec["file"], allow_pickle=False) as saved:
                    np.testing.assert_array_equal(saved["velocity_command"], cmd)
                rec.update(
                    command_source="mmr_input_step",
                    source_dataset=PACKAGE,
                    category="stairs_up",
                    pad=list(pad),
                    attempt=j,
                    source_index=i,
                    original=row["file"],
                    approach_m=approach,
                    mean_cmd=float(cmd[:, 0].mean()),
                    actual_m_s=float(frames[-1, 0] * 50 / len(frames)),
                )
                result.append((i, rec))
                break
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("F11 rollout failed")
    return result


def build(source, output, workers, seed, attempts, limit):
    meta = json.loads((source / "index.json").read_text())
    if meta["velocity_command"]["source"] != "flat_mm_and_stair_progress" or meta["motion_format"] != "ordinary":
        raise ValueError("Expected the immutable mixed dataset with forward stair labels")
    path = source / "clips/terrain.json"
    if sha256(path) != meta["terrain_sha256"]:
        raise ValueError("Changed source terrain")
    geometry = json.loads(path.read_text())
    rows = [r for r in meta["clips"] if r.get("category") == "stairs_up"]
    flat = [r for r in meta["clips"] if r["command_source"] == "mmr_control.cmd"]
    if limit:
        rows = rows[:limit]
    output.mkdir(parents=True, exist_ok=False)
    for group in ("A", "B"):
        (output / group / "clips").mkdir(parents=True)
    dst = output / "B"
    with tempfile.TemporaryDirectory() as temp:
        binary = Path(temp) / "rollout"
        lib = SDK / "lib" / f"{platform.machine()}-linux-gnu" / "libmmr_core.a"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O2",
                "-DMM_PERCEPTION",
                "-I",
                SDK / "include",
                HERE / "rollout.cpp",
                lib,
                "-pthread",
                "-o",
                binary,
            ],
            check=True,
        )
        with ThreadPoolExecutor(workers) as pool:
            futures = [
                pool.submit(
                    batch,
                    binary,
                    dst,
                    meta["joint_names"],
                    rows,
                    geometry,
                    range(j, len(rows), workers),
                    seed,
                    attempts,
                )
                for j in range(workers)
            ]
            pairs = sorted(pair for future in futures for pair in future.result())
    if not pairs:
        raise ValueError("No complete ascent")
    chosen = {i for i, _ in pairs}
    report = {
        "seed": seed,
        "sdk": (SDK / "VERSION").read_text().strip(),
        "package": PACKAGE,
        "attempted": len(rows),
        "matched": len(pairs),
        "attempts": attempts,
        "rejected": [r["file"] for i, r in enumerate(rows) if i not in chosen],
        "source_sha256": sha256(source / "index.json"),
    }
    speeds = [r["mean_cmd"] for _, r in pairs]
    report["cmd_quantiles"] = np.quantile(speeds, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]).tolist()
    report["cmd_histogram"] = np.histogram(speeds, bins=[0, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6])[0].tolist()
    atomic_json(output / "pairing.json", report)
    print({k: v for k, v in report.items() if k != "rejected"}, flush=True)
    for group in ("A", "B"):
        root = output / group
        stair = [rows[i] if group == "A" else rec for i, rec in pairs]
        boxes = {Path(r["file"]).stem: [] for r in flat}
        boxes.update(
            {
                Path(r["file"]).stem: geometry[Path(rows[i]["file"]).stem]
                for (i, _), r in zip(pairs, stair, strict=True)
            }
        )
        all_rows = [dict(r, index=i) for i, r in enumerate(flat + stair)]
        for r in all_rows:
            target = root / r["file"]
            if not target.exists():
                shutil.copyfile(source / r["file"], target)
            if sha256(target) != r["sha256"]:
                raise ValueError(f"Corrupt {target}")
            with np.load(target, allow_pickle=False) as npz:
                if any(k in npz for k in ("mm_future", "mm_version")):
                    raise ValueError("Only fixed realized trajectories are allowed")
        atomic_json(root / "clips/terrain.json", boxes)
        n = sum(r["frames"] for r in all_rows)
        command = dict(meta["velocity_command"])
        if group == "B":
            command.update(
                source="flat_mm_and_f11",
                stairs="mmr_input_step, positive ly and optional LT only",
            )
        stats = {
            "flat_clips": len(flat),
            "stairs_up": len(stair),
            "stair_frames": sum(r["frames"] for r in stair),
        }
        index = dict(
            meta,
            group=group,
            clips=all_rows,
            num_clips=len(all_rows),
            total_frames=n,
            hours=n / 180000,
            coverage=stats,
            velocity_command=command,
            bytes=sum(r["bytes"] for r in all_rows),
            pairing_sha256=sha256(output / "pairing.json"),
            terrain_sha256=sha256(root / "clips/terrain.json"),
        )
        atomic_json(root / "index.json", index)
        print(group, stats, n, sha256(root / "index.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=20261216)
    p.add_argument("--attempts", type=int, default=3)
    p.add_argument("--limit", type=int, default=0)
    build(**vars(p.parse_args()))
