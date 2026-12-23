"""Build an independent XY-only ACP library from tagged flat MM and paired terrain clips."""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from partymimic.acp import chair as seat
from partymimic.acp.commands import flat_labels


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(flat, terrain, out, chair=seat.DEFAULT):
    if chair not in seat.VERSIONS.values():
        raise ValueError(f"Unknown chair reference: {chair}")
    sources = [flat, terrain]
    a, b = [json.loads((d / "index.json").read_text()) for d in sources]
    fields = (
        "version",
        "robot",
        "fps",
        "joint_names",
        "root_body_name",
        "position_unit",
        "quaternion_order",
        "joint_angle_unit",
        "mjcf_sha256",
        "motion_format",
    )
    assert all(a[k] == b[k] for k in fields) and a["fps"] == 50
    assert a["complete"] and b["complete"] and a["config"]["has_yaw"] is False
    terrain_path = terrain / "clips/terrain.json"
    assert sha(terrain_path) == b["terrain_sha256"]
    geom = json.loads(terrain_path.read_text())
    (out / "clips").mkdir(parents=True)
    rows, boxes, counts = [], {}, Counter()
    for src, base in zip(sources, (a, b)):
        for row in base["clips"]:
            file = Path(row["file"])
            name = file.stem
            assert file.parent == Path("clips") and file.suffix == ".npz"
            if base is b and not geom[name]:
                continue
            assert name not in boxes and sha(src / file) == row["sha256"], name
            n = row["frames"]
            kind = "flat" if base is a else row["category"]
            source, original = src / file, row["sha256"]
            geometry = [] if base is a else geom[name]
            if kind == "sit" and chair == seat.DEFAULT:
                root, approved = seat.builtin()
                if name != seat.STATIONARY or not np.allclose(
                    geometry, approved, atol=1e-8, rtol=0
                ):
                    raise ValueError(
                        "Chair geometry differs from the approved quick turn"
                    )
                name, geometry, n = seat.TURN, approved, seat.FRAMES
                file = Path("clips") / f"{name}.npz"
                source, original = root / file.name, seat.SHA256[name]
            assert name not in boxes, name
            boxes[name] = geometry
            with np.load(source, allow_pickle=False) as clip:
                data = {
                    k: clip[k]
                    for k in (
                        "fps",
                        "joint_names",
                        "body_pos_w",
                        "body_quat_w",
                        "joint_pos",
                    )
                }
                assert (
                    data["joint_names"].tolist() == a["joint_names"]
                    and data["fps"].item() == 50
                )
                assert n == len(data["joint_pos"]) and n > 33
                if base is a:
                    flat_labels(clip, n, name)
                    ids = clip["goal_id"]
                    assert np.array_equal(ids > 0, clip["goal_valid"])
                    goals = row["goals"]
                    assert all(not g["has_yaw"] for g in goals)
                    xy = np.asarray(
                        [[0.0, 0.0]] + [g["xy"] for g in goals], dtype=np.float32
                    )
                    assert np.array_equal(xy[ids], clip["goal_xy"])
                    data.update(goal_valid=clip["goal_valid"], goal_xy=clip["goal_xy"])
                if "source_seat_contact" in clip:
                    data["source_seat_contact"] = clip["source_seat_contact"]
            if name == seat.TURN:
                # Keep the exact reviewed bytes, including the seat contact mask.
                shutil.copyfile(source, out / file)
            else:
                np.savez(out / file, **data)
            counts[kind] += 1
            rows.append(
                {
                    "file": str(file),
                    "index": len(rows),
                    "category": kind,
                    "frames": n,
                    "bytes": (out / file).stat().st_size,
                    "sha256": sha(out / file),
                    "source_sha256": original,
                }
            )
    assert counts == {
        "flat": a["num_clips"],
        "box58": b["coverage"]["box58"],
        "sit": b["coverage"]["sit"],
        "stairs_up": b["coverage"]["stairs_up"],
    }
    path = out / "clips/terrain.json"
    path.write_text(json.dumps(boxes, indent=2) + "\n")
    total = sum(r["frames"] for r in rows)
    meta = {k: a[k] for k in fields}
    if chair == seat.DEFAULT:
        meta["chair_reference"] = chair
    meta.update(
        group="acp_goal_xy",
        complete=True,
        terrain_sha256=sha(path),
        coverage=counts,
        source_indices=[sha(d / "index.json") for d in sources],
        total_frames=total,
        hours=total / 180000,
        num_clips=len(rows),
        clips=rows,
    )
    (out / "index.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(counts, total, sha(out / "index.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("flat", "terrain", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--chair",
        choices=seat.VERSIONS.values(),
        default=seat.DEFAULT,
        help="Default quick_turn_v2. Use stationary to reproduce the original XY jobs.",
    )
    build(**vars(parser.parse_args()))
