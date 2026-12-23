"""Keep paired, direct stair ascents. The support check is geometric FK, not measured contact force."""

import argparse
import hashlib
import io
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def save(path, obj):
    raw = (json.dumps(obj, indent=2, allow_nan=False, sort_keys=True) + "\n").encode()
    path.write_bytes(raw)
    return sha(raw)


def soles(model, data, qpos):
    # Sample the long central sole capsules of the T3-27 collision model.
    ids = [model.body(s + "_ankle_roll_link").id for s in ("left", "right")]
    p, R = np.empty((len(qpos), 2, 3)), np.empty((len(qpos), 2, 9))
    for q, pos, mat in zip(qpos, p, R, strict=True):
        data.qpos[:] = q
        mj.mj_kinematics(model, data)
        pos[:] = data.xpos[ids]
        mat[:] = data.xmat[ids]
    offsets = np.array([[-0.06, 0, -0.04], [0.03, 0, -0.04], [0.12, 0, -0.04]])
    return p[:, :, None, :] + offsets @ R.reshape(-1, 2, 3, 3).swapaxes(-1, -2)


def audit(pelvis, feet, boxes):
    b = np.array(boxes)
    b = b[np.argsort(b[:, 2] + b[:, 5])]
    top = b[:, 2] + b[:, 5]
    delta = b[-1, :2] - b[0, :2]
    k = int(np.argmax(abs(delta)))
    j, direction = 1 - k, np.sign(delta[k])
    if (
        abs(delta[k]) < 0.1
        or np.any(abs(b[:, 6]) > 1e-5)
        or np.ptp(b[:, j]) > 0.001
        or np.any(np.diff(top) <= 0)
    ):
        raise ValueError("Expected a straight, axis-aligned staircase")
    x = direction * pelvis[:, k]
    start = direction * b[:, k] - b[:, k + 3]
    end = direction * b[:, k] + b[:, k + 3]
    width = b[:, j + 3].min()
    offset = abs(pelvis[:, j] - b[0, j])
    zone = (x >= start[0] - 0.4) & (x <= start[-1] + 0.4)
    if (
        x[0] > start[0] - 0.05
        or x[-1] < start[-1] + 0.2
        or x[-1] > end[-1]
        or abs(pelvis[-1, 2] - top[-1] - 0.82) > 0.16
    ):
        return "incomplete"
    if offset.max() > min(width - 0.1, 0.35) or offset[zone].max() > min(
        0.30, width - 0.14
    ):
        return "edge"
    if (np.maximum.accumulate(x) - x).max() > 0.18:
        return "reverse"
    # Neither foot may take the side route even if the torso stays inside the bounds.
    foot_x = direction * feet[..., k]
    flight = (foot_x >= start[0] - 0.10) & (foot_x <= start[-1] + 0.25)
    if np.any(flight & (abs(feet[..., j] - b[0, j]) > width - 0.05)):
        return "foot_outside"
    speed = np.linalg.norm(np.gradient(feet, 0.02, axis=0), axis=-1)
    support = []
    for lo, hi, level in zip(start, end, top, strict=True):
        if not np.any((x >= lo) & (x < hi) & (abs(pelvis[:, 2] - level - 0.82) < 0.26)):
            return "missed_tread"
        touch = (
            (foot_x >= lo + 0.01)
            & (foot_x <= hi - 0.01)
            & (abs(feet[..., j] - b[0, j]) <= width - 0.05)
            & (abs(feet[..., 2] - level) <= 0.05)
            & (speed < 0.55)
        )
        support.append(np.any(touch[2:] & touch[1:-1] & touch[:-2]))
    if not support[-1]:
        return "missed_landing"
    if sum(support[:-1]) < min(2, len(top) - 1):
        return "no_step_support"
    return "pass"


def build(source, output, xml, workers):
    roots = [source / g for g in "AB"]
    meta = [json.loads((d / "index.json").read_text()) for d in roots]
    pairing = sha((source / "pairing.json").read_bytes())
    maps = []
    for d, m in zip(roots, meta, strict=True):
        raw = (d / "clips/terrain.json").read_bytes()
        if sha(raw) != m["terrain_sha256"] or m["pairing_sha256"] != pairing:
            raise ValueError("Changed input pairing")
        maps.append(json.loads(raw))
    model = mj.MjModel.from_xml_path(str(xml))
    data = mj.MjData(model)
    names = [model.joint(i).name for i in range(1, model.njnt)]
    if any(m["joint_names"] != names for m in meta):
        raise ValueError("T3 joint order mismatch")
    rows = list(zip(meta[0]["clips"], meta[1]["clips"], strict=True))

    def read(pair):
        a, b = pair
        flat = a["command_source"] == "mmr_control.cmd"
        if flat:
            if a != b or a["source_sha256"] != a["sha256"]:
                raise ValueError("Changed flat reference")
        else:
            pad = b["pad"]
            if (
                b["original"] != a["file"]
                or a["command_source"] != "stair_progress_1s"
                or b["command_source"] != "mmr_input_step"
                or not 0 < pad[1] <= 1
                or not 0 <= pad[4] <= 1
                or any(pad[i] for i in (0, 2, 3, 5, 6))
            ):
                raise ValueError("Non-forward joystick or unpaired ascent")
        boxes = [
            mapping[Path(row["file"]).stem]
            for mapping, row in zip(maps, pair, strict=True)
        ]
        if boxes[0] != boxes[1] or bool(boxes[0]) == flat:
            raise ValueError("Inconsistent geometry")
        poses = []
        for root, row in zip(roots, pair, strict=True):
            path = root / row["file"]
            raw = path.read_bytes()
            if sha(raw) != row["sha256"]:
                raise ValueError(str(path))
            with np.load(io.BytesIO(raw), allow_pickle=False) as f:
                if (
                    any(k in f for k in ("mm_future", "mm_version"))
                    or f["joint_names"].tolist() != names
                ):
                    raise ValueError("Unexpected future predictions or joint names")
                if not flat:
                    cmd = f["velocity_command"]
                    q = np.column_stack(
                        [f["body_pos_w"][:, 0], f["body_quat_w"][:, 0], f["joint_pos"]]
                    )
                    if (
                        not np.isfinite(q).all()
                        or not np.isfinite(cmd).all()
                        or np.any(cmd[:, 1:] != 0)
                        or np.any(cmd[:, 0] < 0)
                        or f["fps"].item() != 50
                    ):
                        raise ValueError(str(path))
                    poses.append(q)
        return boxes[0], poses

    kept, rejected, stats = [], [], [Counter(), Counter()]
    with ThreadPoolExecutor(workers) as pool:
        for i, (boxes, poses) in enumerate(pool.map(read, rows)):
            if not poses:
                kept.append(i)
                continue
            verdict = [audit(q[:, :3], soles(model, data, q), boxes) for q in poses]
            for col, v in zip(stats, verdict, strict=True):
                col[v] += 1
            if verdict == ["pass", "pass"]:
                kept.append(i)
            else:
                rejected.append([rows[i][0]["file"], *verdict])
    speed = [rows[i][1]["mean_cmd"] for i in kept if "original" in rows[i][1]]
    if not speed:
        raise ValueError(f"No complete paired ascent {stats}")
    bins = [0, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6]
    report = {
        "pairing_sha256": pairing,
        "xml_sha256": sha(xml.read_bytes()),
        "checks": dict(zip("AB", stats)),
        "stairs_up": len(speed),
        "flat_clips": len(kept) - len(speed),
        "cmd_quantiles": np.quantile(speed, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]).tolist(),
        "cmd_histogram": np.histogram(speed, bins=bins)[0].tolist(),
        "cmd_bins": bins,
    }
    print(report, flush=True)
    output.mkdir(parents=True, exist_ok=False)
    audit_sha = save(output / "audit.json", dict(report, rejected=rejected))
    for g, root, m, mapping in zip("AB", roots, meta, maps, strict=True):
        dst = output / g
        (dst / "clips").mkdir(parents=True)
        records = [dict(m["clips"][i], index=j) for j, i in enumerate(kept)]

        def copy_clip(r, root=root, dst=dst):
            raw = (root / r["file"]).read_bytes()
            if sha(raw) != r["sha256"]:
                raise ValueError(r["file"])
            (dst / r["file"]).write_bytes(raw)

        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(copy_clip, records))
        keys = [Path(r["file"]).stem for r in records]
        terrain = save(dst / "clips/terrain.json", {k: mapping[k] for k in keys})
        n = sum(r["frames"] for r in records)
        coverage = {
            "flat_clips": len(records) - len(speed),
            "stairs_up": len(speed),
            "stair_frames": sum(
                r["frames"] for r in records if r["command_source"] != "mmr_control.cmd"
            ),
        }
        idx = dict(
            m,
            clips=records,
            num_clips=len(records),
            total_frames=n,
            hours=n / 180000,
            bytes=sum(r["bytes"] for r in records),
            coverage=coverage,
            terrain_sha256=terrain,
            ascent_audit_sha256=audit_sha,
        )
        print(g, coverage, n, save(dst / "index.json", idx), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "output", "xml"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    build(**vars(p.parse_args()))
