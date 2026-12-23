"""Append audited, forward-facing stair descents to a complete ACP XY library.

Run as python -m tools.data.acp_add_descents BASE STAIRS OUT XML on the data host.
"""

import argparse
import io
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from .audit_depth_stairs import audit, save, sha, soles


def descent(q, feet, boxes):
    # Apply the ascent corridor, tread coverage and support checks in reverse
    # time only here. Neither the bytes of the clip nor its scene are changed.
    reason = audit(q[::-1, :3], feet[::-1], boxes)
    if reason != "pass":
        return reason
    if abs(q[-1, 2] - .82) > .16 or q[0, 2] - q[-1, 2] < .4:
        return "incomplete_drop"
    b = np.asarray(boxes)
    axis = b[0, :2] - b[-1, :2]
    axis /= np.linalg.norm(axis)
    w, x, y, z = q[:, 3:7].T
    forward = np.stack((1 - 2*(y*y + z*z), 2*(x*y + w*z)), axis=-1)
    if np.quantile(forward @ axis, .10) < .65:
        return "not_forward"
    # Require a sustained landing on the lower floor beyond the lowest tread.
    end = b[0, :2] @ axis + b[0, 3:5] @ abs(axis)
    speed = np.linalg.norm(np.gradient(feet, .02, axis=0), axis=-1)
    ground = (feet[..., :2] @ axis > end + .01) & (abs(feet[..., 2]) < .05) & (speed < .55)
    if not np.any(ground[2:] & ground[1:-1] & ground[:-2]):
        return "no_floor_support"
    return "pass"


def read_library(root):
    raw = (root / "index.json").read_bytes()
    meta = json.loads(raw)
    terrain = (root / "clips/terrain.json").read_bytes()
    if not meta["complete"] or sha(terrain) != meta["terrain_sha256"]:
        raise ValueError(f"Incomplete library or changed terrain: {root}")
    return meta, json.loads(terrain), sha(raw)


def build(base, stairs, out, xml, workers=12):
    a, scenes, source = read_library(base)
    b, terrain, original = read_library(stairs)
    if a["group"] != "acp_goal_xy" or set(a["coverage"]) != {"flat", "box58", "stairs_up", "sit"}:
        raise ValueError("Expected ACP XY with ascents and the chair")
    for key in ("robot", "fps", "joint_names", "root_body_name", "position_unit",
                "quaternion_order", "joint_angle_unit", "mjcf_sha256"):
        if a[key] != b[key]:
            raise ValueError(f"Incompatible motion inputs: {key}")
    model = mj.MjModel.from_xml_path(str(xml))
    data = mj.MjData(model)
    names = [model.joint(i).name for i in range(1, model.njnt)]
    if (sha(xml.read_bytes()) != a["mjcf_sha256"] or a["joint_names"] != names
            or a["fps"] != 50 or a["quaternion_order"] != "wxyz"):
        raise ValueError("Expected the dataset's T3_27 model at 50 Hz")
    out.mkdir(parents=True, exist_ok=False)
    (out / "clips").mkdir()

    def read(root, row):
        path = Path(row["file"])
        if path.parent != Path("clips") or path.suffix != ".npz":
            raise ValueError(path)
        raw = (root / path).read_bytes()
        if len(raw) != row["bytes"] or sha(raw) != row["sha256"]:
            raise ValueError(f"Changed clip {path}")
        return raw

    def copy_base(row):
        (out / row["file"]).write_bytes(read(base, row))

    def read_down(row):
        raw = read(stairs, row)
        with np.load(io.BytesIO(raw), allow_pickle=False) as clip:
            if (set(clip.files) != {"fps", "joint_pos", "body_pos_w", "body_quat_w", "joint_names"}
                    or clip["fps"].item() != 50 or clip["joint_names"].tolist() != names):
                raise ValueError(row["file"])
            q = np.column_stack((clip["body_pos_w"][:, 0], clip["body_quat_w"][:, 0], clip["joint_pos"]))
            if (q.shape != (row["frames"], 34) or not np.isfinite(q).all()
                    or not np.allclose(np.linalg.norm(q[:, 3:7], axis=1), 1., atol=1e-5)):
                raise ValueError(row["file"])
        return row, raw, q

    rows = a["clips"].copy()
    checks, rejected = Counter(), {}
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(copy_base, rows))
        candidates = [r for r in b["clips"] if r["category"] == "stairs_down"]
        for row, raw, q in pool.map(read_down, candidates):
            name = Path(row["file"]).stem
            boxes = terrain[name]
            if (name in scenes or not 5 <= len(boxes) <= 7
                    or not np.all(np.diff([g[2]+g[5] for g in boxes]) > .01)):
                raise ValueError(f"Unexpected terrain: {name}")
            result = "source_error" if "error" in (row.get("quality_status"), row.get("source_quality_status")) else (
                descent(q, soles(model, data, q), boxes))
            checks[result] += 1
            if result != "pass":
                rejected[name] = result
                continue
            (out / row["file"]).write_bytes(raw)
            scenes[name] = boxes
            entry = {k: row[k] for k in ("file", "category", "frames", "bytes", "sha256")}
            rows.append(dict(entry, index=len(rows), source_sha256=row["sha256"]))
    if not checks["pass"]:
        raise ValueError(f"No valid descents: {checks}")
    audit_sha = save(out / "descent_audit.json", dict(base=source, source=original, checks=checks,
                                                      rejected=rejected, xml_sha256=a["mjcf_sha256"]))
    geom_sha = save(out / "clips/terrain.json", scenes)
    frames = sum(r["frames"] for r in rows)
    counts = Counter(r["category"] for r in rows)
    index = dict(a, terrain_sha256=geom_sha, descent_audit_sha256=audit_sha, coverage=counts,
                 source_indices=[*a["source_indices"], original], total_frames=frames, hours=frames / 180000,
                 num_clips=len(rows), clips=rows)
    print(checks, counts, frames, save(out / "index.json", index), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "stairs", "out", "xml"):
        parser.add_argument(key, type=Path)
    build(**vars(parser.parse_args()))
