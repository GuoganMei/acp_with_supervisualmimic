"""Publish a self-contained, byte-for-byte Stage 1 subset of the reviewed five-terrain XY library."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

SOURCE = "f7cc607246ef60cc016f60336c591746dd67ce93d8f48f675f67d7170c1be906"
SUBSETS = {
    "no_box": dict(flat=600, stairs_up=1203, stairs_down=1036, sit=1),
    "flat_sit": dict(flat=600, sit=1),
    "flat_only": dict(flat=600),
}


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Changed source file {path}")
    return data


def serialize(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def subset(source, destination, name):
    expected = SUBSETS[name]
    idx = json.loads(checked(source / "index.json", SOURCE))
    geometry = json.loads(checked(source / "clips/terrain.json", idx["terrain_sha256"]))
    rows = [dict(row) for row in idx["clips"] if row["category"] in expected]
    if Counter(row["category"] for row in rows) != expected:
        raise ValueError("Unexpected task coverage")
    destination.mkdir(exist_ok=False, parents=True)
    clips = destination / "clips"
    clips.mkdir()
    terrain = {}
    for i, row in enumerate(rows):
        row["index"] = i
        path = Path(row["file"])
        terrain[path.stem] = geometry[path.stem]
        (destination/path).write_bytes(checked(source/path, row["sha256"]))
    if len(terrain) != len(rows):
        raise ValueError("Duplicate motion names")
    if "stairs_down" in expected:
        audit = checked(source / "descent_audit.json", idx["descent_audit_sha256"])
        (destination / "descent_audit.json").write_bytes(audit)
    else:
        idx.pop("descent_audit_sha256")
    raw = serialize(terrain)
    (clips / "terrain.json").write_bytes(raw)
    frames = sum(r["frames"] for r in rows)
    idx.update(clips=rows, num_clips=len(rows), total_frames=frames, hours=frames/idx["fps"]/3600,
               coverage=expected, source_indices=[SOURCE], stage1_subset=name,
               terrain_sha256=hashlib.sha256(raw).hexdigest())
    manifest = serialize(idx)
    (destination / "index.json").write_bytes(manifest)
    print(name, len(rows), frames, hashlib.sha256(manifest).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("name", choices=SUBSETS)
    args = parser.parse_args()
    subset(args.source, args.destination, args.name)
