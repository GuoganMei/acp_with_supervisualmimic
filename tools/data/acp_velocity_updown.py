"""Extend Stage 1 L's velocity library with the audited down stairs and quick-turn chair.

python -m tools.data.acp_velocity_updown VELOCITY XY_UPDOWN OUT
"""
import argparse
import io
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from partymimic.acp import chair
from .acp_add_descents import read_library
from .audit_depth_stairs import save, sha
from .t3_depth_stairs import stair_command


def descent_command(root, boxes):
    """Reverse time only for the one-second flight-axis progress estimator."""
    return stair_command(root[::-1], boxes)[::-1].copy()


def build(velocity, xy, out, workers=8):
    old, scenes, old_hash = read_library(velocity)
    other, geometry, xy_hash = read_library(xy)
    if (old["group"] != "box58_stairs" or other["group"] != "acp_goal_xy"
            or other["chair_reference"] != chair.DEFAULT or old["fps"] != 50):
        raise ValueError("Expected L velocity and quick-turn XY up/down libraries")
    for key in ("robot", "fps", "joint_names", "mjcf_sha256", "motion_format", "quaternion_order",
                "position_unit", "joint_angle_unit", "root_body_name"):
        if other[key] != old[key]:
            raise ValueError(f"Different robot or units: {key}")
    rows = [dict(row, category=row.get("category", "flat")) for row in old["clips"]]
    common = {r["file"]: r["sha256"] for r in rows if r["category"] != "flat"}
    paired = {r["file"]: r["source_sha256"] for r in other["clips"] if r["category"] in ("box58", "stairs_up")}
    if common != paired or any(scenes[Path(k).stem] != geometry[Path(k).stem] for k in common):
        raise ValueError("Original box / ascent motions or scenes differ")
    extra = [r for r in other["clips"] if r["category"] in ("stairs_down", "sit")]
    if (len(extra) != 1 + other["coverage"]["stairs_down"] or
            set(scenes).intersection(Path(r["file"]).stem for r in extra)):
        raise ValueError("Unexpected extra clips or name collisions")
    out.mkdir(parents=True, exist_ok=False)
    (out / "clips").mkdir()
    for root, index, name in ((velocity, old, "audit"), (velocity, old, "ascent_audit"),
                              (xy, other, "descent_audit")):
        raw = (root / f"{name}.json").read_bytes()
        if sha(raw) != index[f"{name}_sha256"]:
            raise ValueError(f"Invalid {name} checksum")
        (out / f"{name}.json").write_bytes(raw)

    def read(root, row):
        path = Path(row["file"])
        if path.parent != Path("clips") or path.suffix != ".npz":
            raise ValueError(path)
        data = (root / path).read_bytes()
        if sha(data) != row["sha256"] or len(data) != row["bytes"]:
            raise ValueError(f"Changed clip {path}")
        return data

    def copy(row):
        (out / row["file"]).write_bytes(read(velocity, row))

    def append(row):
        name = Path(row["file"]).stem
        with np.load(io.BytesIO(read(xy, row)), allow_pickle=False) as z:
            data = dict(z)
        if any(k.startswith("goal") or k == "velocity_command" for k in data):
            raise ValueError(f"Ambiguous command labels on {name}")
        if row["category"] == "stairs_down":
            cmd = descent_command(data["body_pos_w"][:, 0], geometry[name])
            source = "descent_progress_1s"
        else:
            if name != chair.TURN or row["sha256"] != chair.SHA256[name]:
                raise ValueError("Unexpected chair")
            cmd = chair.builtin_velocity(name, row["frames"])
            source = "quick_turn_sdk_then_stop"
        if cmd.shape != (row["frames"], 3) or not np.isfinite(cmd).all() or cmd[:, 0].max() <= 0:
            raise ValueError(f"Invalid command {name}")
        stream = io.BytesIO()
        np.savez_compressed(stream, **data, velocity_command=cmd)
        raw = stream.getvalue()
        (out / row["file"]).write_bytes(raw)
        return dict(row, bytes=len(raw), source_sha256=row["sha256"], sha256=sha(raw), command_source=source)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(copy, rows))
        for row in pool.map(append, extra):
            name = Path(row["file"]).stem
            scenes[name] = geometry[name]
            rows.append(dict(row, index=len(rows)))
    counts = Counter(r["category"] for r in rows)
    frames = sum(r["frames"] for r in rows)
    if counts != dict(other["coverage"], flat=old["coverage"]["flat_clips"]):
        raise ValueError(counts)
    meta = {k: old[k] for k in ("version", "complete", "robot", "fps", "joint_names", "mjcf_sha256",
                                 "position_unit", "joint_angle_unit", "root_body_name", "quaternion_order",
                                 "motion_format", "audit_sha256", "ascent_audit_sha256")}
    meta.update(group="acp_velocity_updown", coverage=counts, source_indices=[old_hash, xy_hash],
                velocity_command=dict(old["velocity_command"], source="L_velocity_plus_down_and_turn"),
                chair_reference=chair.DEFAULT, descent_audit_sha256=other["descent_audit_sha256"],
                terrain_sha256=save(out / "clips/terrain.json", scenes), total_frames=frames,
                hours=frames / 180000, num_clips=len(rows), bytes=sum(r["bytes"] for r in rows), clips=rows)
    print(counts, frames, save(out / "index.json", meta), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("velocity", "xy", "out"):
        parser.add_argument(arg, type=Path)
    build(**vars(parser.parse_args()))
