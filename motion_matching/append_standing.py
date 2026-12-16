"""Publish a new flat + stairs dataset. Existing clips retain their sorted bin offsets."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from standing import metrics


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def publish(old, stand, out):
    base, extra = [json.loads((path/"index.json").read_text()) for path in (old, stand)]
    for key in ("robot", "joint_names", "mjcf_sha256", "fps", "motion_format", "root_body_name",
                "quaternion_order", "position_unit", "joint_angle_unit"):
        assert base[key] == extra[key], key
    assert base["complete"] and extra["complete"] and extra["config"]["standing_only"]
    assert base["motion_format"] == "motion_matching" and base["fps"] == 50
    terrain = json.loads((old/"clips/terrain.json").read_text())
    assert sha(old/"clips/terrain.json") == base["terrain_sha256"]
    added = extra["clips"]
    assert max(c["file"] for c in base["clips"]) < min(c["file"] for c in added)
    out.mkdir()
    (out/"clips").mkdir()
    shutil.copytree(old/"flat_metadata", out/"flat_metadata")
    (out/"standing_metadata").mkdir()
    for name in ["index.json", "config.json"]:
        shutil.copyfile(stand/name, out/"standing_metadata"/name)
    for row in added:
        assert row["mm_version"] == 2 and row["mm_precision"] == "mixed"
        assert row["frames"] == round(extra["config"]["seconds"]*50)
        terrain[Path(row["file"]).stem] = []
    rows = base["clips"]+added
    assert len(terrain) == len(rows)

    def copy(row):
        name = row["file"]
        standing = "standing" in row
        path = out/name
        shutil.copyfile((stand if standing else old)/name, path)
        assert sha(path) == row["sha256"], name
        if standing:
            with np.load(path) as f:
                j = f["joint_pos"]
                assert j.shape == (row["frames"], 27) and f["mm_future"].shape == (len(j), 11, 34)
                stats = metrics(f["body_pos_w"][:, 0], f["body_quat_w"][:, 0], j, 50)
                assert all(stats[k] <= v for k, v in extra["config"]["standing"]["limits"].items())
                return j.mean(axis=0)

    with ThreadPoolExecutor(16) as pool:
        means = np.stack([m for m in pool.map(copy, rows) if m is not None])
    print("mean pose spread (rad)", np.ptp(means, axis=0).round(3), flush=True)
    assert len(list((out/"clips").glob("*.npz"))) == len(rows)
    terrain_path = out/"clips/terrain.json"
    terrain_path.write_text(json.dumps(terrain))
    total = sum(c["frames"] for c in rows)
    base.update(clips=rows, num_clips=len(rows), total_frames=total, hours=total/50/3600,
                bytes=sum(c["bytes"] for c in rows), terrain_sha256=sha(terrain_path),
                standing_index="standing_metadata/index.json", standing_index_sha256=sha(stand/"index.json"),
                parent_index=str(old/"index.json"), parent_index_sha256=sha(old/"index.json"))
    base["datasets"]["mm_standing"] = len(added)
    tmp = out/"index.json.tmp"
    tmp.write_text(json.dumps(base, indent=2))
    tmp.rename(out/"index.json")
    print(sha(out/"index.json"), len(rows), total, base["datasets"])


if __name__ == "__main__":
    publish(*map(Path, sys.argv[1:]))
