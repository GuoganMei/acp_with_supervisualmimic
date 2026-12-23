"""Build an independent 50 Hz dataset: unchanged commanded flat clips plus forward stair ascents."""

import argparse
import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stair_command(pos, boxes, fps=50):
    """Infer intent offline. Suppress step oscillations and project onto the ascending flight axis."""
    if fps != 50 or len(pos) < 51 or not np.isfinite(pos).all():
        raise ValueError("Expected a finite 50 Hz pelvis trajectory of at least one second")
    b = np.asarray(boxes, dtype=np.float64)
    if b.ndim != 2 or b.shape[1] != 7 or not 2 <= len(b) <= 16 or not np.isfinite(b).all():
        raise ValueError("Missing or invalid staircase")
    b = b[np.argsort(b[:, 2] + b[:, 5])]
    axis = b[-1, :2] - b[0, :2]
    if np.linalg.norm(axis) < 0.1:
        raise ValueError("Degenerate flight")
    axis /= np.linalg.norm(axis)
    distance = pos[:, :2] @ axis
    if distance[-1] - distance[0] < 0.5 or pos[-1, 2] - pos[0, 2] < 0.15:
        raise ValueError("Expected a forward ascent")
    t = np.arange(len(distance))
    lo, hi = np.maximum(0, t - 25), np.minimum(len(t) - 1, t + 25)
    speed = (distance[hi] - distance[lo]) * fps / (hi - lo)
    cmd = np.zeros((len(t), 3), np.float32)
    cmd[:, 0] = np.clip(np.where(speed < 0.08, 0.0, speed), 0.0, 2.0)
    return cmd


def build(flat, stairs, output, workers=6):
    fm, sm = (json.loads((d / "index.json").read_text()) for d in (flat, stairs))
    for k in ("robot", "fps", "joint_names", "quaternion_order"):
        if fm[k] != sm[k]:
            raise ValueError(f"Source mismatch: {k}")
    if fm["robot"] != "t3_27dof" or fm["fps"] != 50 or fm["velocity_command"]["source"] != "mmr_control.cmd":
        raise ValueError("Expected commanded T3 flat clips at 50 Hz")
    terrain = stairs / "clips/terrain.json"
    if sha(terrain) != sm["terrain_sha256"]:
        raise ValueError("Changed stair geometry")
    geometry = json.loads(terrain.read_text())
    climbs = [r for r in sm["clips"] if r.get("category") == "stairs_up"]
    if not climbs or not fm["clips"]:
        raise ValueError("Both terrain groups are required")
    output.mkdir(parents=True, exist_ok=False)
    clips = output / "clips"
    clips.mkdir()
    todo = [(flat, r, False) for r in fm["clips"]] + [(stairs, r, True) for r in climbs]
    if len({r["file"] for _, r, _ in todo}) != len(todo):
        raise ValueError("Duplicate clip names")

    def convert(item):
        directory, row, uphill = item
        path = directory / row["file"]
        dest = clips / path.name
        if row["file"] != f"clips/{path.name}" or sha(path) != row["sha256"]:
            raise ValueError(f"Source mismatch: {path}")
        boxes = geometry[path.stem] if uphill else []
        with np.load(path, allow_pickle=False) as a:
            if a["joint_names"].tolist() != fm["joint_names"] or a["fps"].item() != 50:
                raise ValueError(str(path))
            if uphill:
                cmd = stair_command(a["body_pos_w"][:, 0], boxes)
                np.savez(dest, **a, velocity_command=cmd)
            else:
                cmd = a["velocity_command"]
                shutil.copyfile(path, dest)
        with np.load(dest, allow_pickle=False) as d:
            if (
                cmd.shape != (row["frames"], 3)
                or cmd.dtype != np.float32
                or not np.isfinite(cmd).all()
                or not np.array_equal(d["velocity_command"], cmd)
            ):
                raise ValueError(str(dest))
        record = dict(
            row,
            bytes=dest.stat().st_size,
            sha256=sha(dest),
            source_sha256=row["sha256"],
            command_source="stair_progress_1s" if uphill else "mmr_control.cmd",
        )
        if not uphill and record["sha256"] != row["sha256"]:
            raise ValueError(f"Flat clip changed: {path}")
        return record, boxes, cmd[:, 0] if uphill else None

    with ThreadPoolExecutor(workers) as pool:
        records = list(pool.map(convert, todo))
    mapping = {Path(r["file"]).stem: b for r, b, _ in records}
    (clips / "terrain.json").write_text(json.dumps(mapping, sort_keys=True, allow_nan=False))
    rows = [dict(r, index=i) for i, (r, _, _) in enumerate(records)]
    speed = np.concatenate([v for _, _, v in records if v is not None])
    frames = sum(r["frames"] for r in rows)
    command = dict(
        fm["velocity_command"],
        source="flat_mm_and_stair_progress",
        stairs="1 s centered horizontal ascent, vy=wz=0; pseudo-label",
    )
    meta = dict(
        fm,
        clips=rows,
        num_clips=len(rows),
        total_frames=frames,
        hours=frames / 180000,
        bytes=sum(r["bytes"] for r in rows),
        velocity_command=command,
        terrain_sha256=sha(clips / "terrain.json"),
        source_indices={str(d): sha(d / "index.json") for d in (flat, stairs)},
        coverage={
            "flat_clips": len(fm["clips"]),
            "stairs_up": len(climbs),
            "stair_frames": len(speed),
            "stair_vx_p01_p10_p50_p90_p99": np.quantile(speed, [0.01, 0.1, 0.5, 0.9, 0.99]).tolist(),
        },
    )
    (output / "index.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    print(meta["coverage"], frames, sha(output / "index.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("flat", "stairs", "output"):
        p.add_argument("--" + field, type=Path, required=True)
    build(**vars(p.parse_args()))
