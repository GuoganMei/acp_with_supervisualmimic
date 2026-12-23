"""Merge pinned continuous box58 and audited A stair datasets, deduplicating fixed flat clips."""

import hashlib
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def merge(base, stairs, out):
    hashes = [sha(d / "index.json") for d in (base, stairs)]
    assert hashes == [
        "e7fb6ba49df250655447ea8414027311c3270414e5980921fa681d473b3c35a1",
        "01ec3a00868499e3e29904cf2bdf082a6a0fa92d43202fa1f256ee6321ba0a45",
    ]
    box, up = [json.loads((d / "index.json").read_text()) for d in (base, stairs)]
    for k in ("robot", "fps", "joint_names", "motion_format", "quaternion_order"):
        assert box[k] == up[k]
    clips = out / "clips"
    clips.mkdir(parents=True)
    for src, dst, key in [
        (base / "audit.json", "audit.json", box["audit_sha256"]),
        (stairs.parent / "audit.json", "ascent_audit.json", up["ascent_audit_sha256"]),
    ]:
        shutil.copyfile(src, out / dst)
        assert sha(out / dst) == key
    rows, geometry, sources, flats = [], {}, [], set()
    for root, meta in ((base, box), (stairs, up)):
        path = root / "clips/terrain.json"
        assert sha(path) == meta["terrain_sha256"]
        geom = json.loads(path.read_text())
        if root == stairs:
            assert {
                r["sha256"]
                for r in up["clips"]
                if r["command_source"] == "mmr_control.cmd"
            } == flats
        for row in meta["clips"]:
            name = Path(row["file"]).stem
            boxes = geom[name]
            if not boxes:
                assert row["command_source"] == "mmr_control.cmd"
                if root == stairs:
                    assert row["sha256"] in flats
                    continue
                flats.add(row["sha256"])
            elif root == stairs:
                assert (
                    row["category"] == "stairs_up"
                    and row["command_source"] == "stair_progress_1s"
                    and 5 <= len(boxes) <= 7
                )
            else:
                assert row["category"] == "box58" and len(boxes) == 1
            assert name not in geometry and row["file"] == f"clips/{name}.npz"
            geometry[name] = boxes
            rows.append(dict(row, index=len(rows)))
            sources.append(root)
    assert len(rows) == 1995 and len(flats) == 640

    def copy(item):
        root, row = item
        path = out / row["file"]
        shutil.copyfile(root / row["file"], path)
        assert path.stat().st_size == row["bytes"] and sha(path) == row["sha256"], path

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(copy, zip(sources, rows)))
    terrain = clips / "terrain.json"
    terrain.write_text(json.dumps(geometry, sort_keys=True, allow_nan=False))
    frames = sum(r["frames"] for r in rows)
    box["velocity_command"]["source"] = "flat_mm_box_hold_stair_progress"
    box.update(
        group="box58_stairs",
        clips=rows,
        num_clips=len(rows),
        total_frames=frames,
        hours=frames / 180000,
        bytes=sum(r["bytes"] for r in rows),
        source_indices=hashes,
        terrain_sha256=sha(terrain),
        pairing_sha256=up["pairing_sha256"],
        ascent_audit_sha256=up["ascent_audit_sha256"],
        coverage={"flat_clips": 640, "box58": 152, "stairs_up": 1203},
    )
    (out / "index.json").write_text(json.dumps(box, indent=2, allow_nan=False))
    print(box["coverage"], frames, sha(out / "index.json"))


if __name__ == "__main__":
    merge(*map(Path, sys.argv[1:]))
