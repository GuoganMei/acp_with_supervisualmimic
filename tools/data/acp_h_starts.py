"""Build the H3/H7 start bank. Preserve the complete G3 library and all active goal labels."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

SOURCE = "f7cc607246ef60cc016f60336c591746dd67ce93d8f48f675f67d7170c1be906"
WAIT, ACTIVE, JOIN = 150, 121, 20


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    return sha(path)


def source_clips(source, dest):
    # The remote mount supplies the original immutable clips. Only new clips are uploaded.
    assert sha(source / "index.json") == SOURCE
    idx = json.loads((source / "index.json").read_text())
    for row in idx["clips"]:
        f = source / row["file"]
        out = dest / row["file"]
        if out.is_symlink():
            assert out.resolve() == f.resolve()
        else:
            out.symlink_to(f.resolve())
    return idx


def sequences(z):
    x = z["body_pos_w"][:, 0, :2]
    w, a, b, c = z["body_quat_w"][:, 0].T
    yaw = np.unwrap(np.arctan2(2 * (w * c + a * b), 1 - 2 * (b * b + c * c)))
    valid, goal = z["goal_valid"], z["goal_xy"]
    ts = np.arange(len(x))
    v = np.linalg.norm(x[np.minimum(len(x) - 1, ts + 5)] - x[np.maximum(ts - 5, 0)], axis=1) * 5
    # A 2 s ordinary window must move throughout, without a stop or a goal switch.
    moving = valid & (v > 0.16) & (np.linalg.norm(np.diff(goal, axis=0, prepend=goal[:1]), axis=-1) < 0.01)
    count = np.r_[0, moving.cumsum()]
    walk = np.flatnonzero(count[101:] - count[:-101] == 101)
    starts, stops = [], []
    for t in (np.flatnonzero(valid[1:] & ~valid[:-1]) + 1).tolist():
        if (
            t < JOIN
            or t + ACTIVE > len(x)
            or valid[t - JOIN : t].any()
            or not valid[t : t + ACTIVE].all()
            or np.linalg.norm(goal[t : t + ACTIVE] - goal[t], axis=-1).max() > 1e-5
            or v[t] > 0.20
            or np.linalg.norm(x[t] - x[t - JOIN]) > 0.04
        ):
            continue
        delta = goal[t] - x[t]
        distance = np.linalg.norm(delta)
        ends = np.linalg.norm(goal[t] - x[t + 110])
        if distance - ends < 0.3 or np.linalg.norm(x[t + 110] - x[t]) < 0.4:
            continue
        angle = (np.arctan2(delta[1], delta[0]) - yaw[t] + np.pi) % (2 * np.pi) - np.pi
        turn = yaw[t + 35] - yaw[t]
        if abs(angle) <= 1.1 and np.linalg.norm(x[t + 75] - x[t]) > 0.30:
            kind = "start"
        elif abs(angle) >= 1.25 and abs(turn) > 0.7 and np.linalg.norm(x[t + 35] - x[t]) < 0.18:
            kind = "turn"
        else:
            continue
        starts.append(
            {
                "kind": kind,
                "t": t,
                "angle": float(angle),
                "distance": float(distance),
                "yaw35": float(turn),
                "progress": float(distance - ends),
                "yaw": float(yaw[t - JOIN]),
            }
        )
    for t in (np.flatnonzero(~valid[1:] & valid[:-1]) + 1).tolist():
        if (
            t >= 75
            and t + 25 < len(x)
            and valid[t - 75 : t].all()
            and not valid[t : t + 26].any()
            and v[t - 75 : t - 40].mean() > 0.2
            and v[t : t + 25].mean() < 0.12
            and np.linalg.norm(x[t] - x[t - 75]) > 0.32
        ):
            stops.append(t - 75)
    return walk[::10].tolist(), starts, stops


def prefix(z, event, q0):
    """Blend only the preceding idle poses. From the first valid goal onward keep the source bitwise."""
    from partymimic.acp.goals import STAND

    t = event["t"]
    data = {k: z[k].copy() for k in ("fps", "joint_names")}
    yaw = event["yaw"]
    quat = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
    quat *= 1 if quat @ z["body_quat_w"][t - JOIN, 0] > 0 else -1
    zero = {
        "joint_pos": q0,
        "body_pos_w": np.array([[*z["body_pos_w"][t - JOIN, 0, :2], STAND]]),
        "body_quat_w": quat[None],
        "goal_valid": False,
        "goal_xy": np.zeros(2),
    }
    u = np.linspace(0, 1, JOIN - 1)
    blend = np.r_[u * u * u * (10 + u * (-15 + 6 * u)), 1.0]
    for k, v in zero.items():
        original = z[k]
        x = np.empty((WAIT + ACTIVE, *original.shape[1:]), dtype=original.dtype)
        x[:WAIT] = v
        if k not in ("goal_valid", "goal_xy"):
            raw = original[t - JOIN : t]
            if k == "body_quat_w":
                raw = np.where((raw * quat).sum(-1, keepdims=True) < 0, -raw, raw)
            arr = v + blend.reshape((JOIN,) + (1,) * (raw.ndim - 1)) * (raw - v)
            if k == "body_quat_w":
                arr /= np.linalg.norm(arr, axis=-1, keepdims=True)
            x[WAIT - JOIN : WAIT] = arr
        x[WAIT:] = original[t : t + ACTIVE]
        data[k] = x
    return data


def check_feet(all_data, robot):
    """Adjust height on the blend only, rejecting skew, penetration or a discontinuous join."""
    import torch

    from partymimic.acp.geometry import Sites
    from partymimic.kinematics import Kinematics
    from partymimic.rotations import quat_to_mat

    kin = Kinematics(robot, "cpu")
    sites = Sites(robot, kin, "cpu")
    at = slice(WAIT - JOIN - 1, WAIT + 4)

    def get(key):
        return torch.from_numpy(np.stack([d[key][at] for d in all_data])).flatten(0, 1)

    x, r, q = get("body_pos_w")[:, 0], quat_to_mat(get("body_quat_w")[:, 0]), get("joint_pos")
    foot = []
    for p, rot, j in zip(x.split(4096), r.split(4096), q.split(4096)):
        pos, body, *_ = kin.forward(p, rot, torch.zeros_like(p), torch.zeros_like(p), j, torch.zeros_like(j))
        centers = pos[:, sites.ids[:2], None] + sites.xyz[:2] @ body[:, sites.ids[:2]].transpose(-1, -2)
        foot.append((centers[..., 2] - sites.r[:2]).amin(-1))
    gap = torch.cat(foot).view(len(all_data), -1, 2).numpy()
    results = []
    for d, h in zip(all_data, gap):
        # No correction on the active part, or on the last two exact idle poses.
        correction = 0.0008 - h[1 : JOIN - 1].min(-1)
        correction[-4:] *= np.array([0.9, 0.6, 0.3, 0.1])
        h[1 : JOIN - 1] += correction[:, None]
        d["body_pos_w"][WAIT - JOIN : WAIT - 2, 0, 2] += correction
        p, q = d["body_pos_w"][at, 0], d["joint_pos"][at]
        r = d["body_quat_w"][at, 0]
        a = 2 * np.arccos(np.abs((r[1:] * r[:-1]).sum(-1)).clip(0, 1))
        results.append(
            {
                "gap_min": float(h.min()),
                "gap_support_max": float(h.min(-1).max()),
                "max_step": float(np.linalg.norm(np.diff(p, axis=0), axis=-1).max()),
                "max_joint": float(np.max(np.abs(np.diff(q, axis=0)))),
                "max_angle": float(a.max()),
            }
        )
    return results


def build(source, dest):
    from partymimic.robot import get_robot

    robot = get_robot("t3_27dof")
    q0 = np.array(robot.default_joint_pos_list(), dtype=np.float32)
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "clips").mkdir()
    idx = source_clips(source, dest)
    terrain = json.loads((source / "clips/terrain.json").read_text())
    shutil.copyfile(source / "descent_audit.json", dest / "descent_audit.json")
    bank = {"walk": {}, "stop": {}, "hold": [], "start": [], "turn": []}
    candidates = []
    for row in idx["clips"]:
        if row["category"] != "flat":
            continue
        raw = source / row["file"]
        assert sha(raw) == row["sha256"]
        with np.load(raw, allow_pickle=False) as z:
            if not z["goal_valid"].any():
                bank["hold"].append(raw.stem)
                continue
            walk, starts, stops = sequences(z)
            if walk:
                bank["walk"][raw.stem] = walk
            if stops:
                bank["stop"][raw.stem] = stops
            for e in starts:
                candidates.append({**e, "source": raw.stem})
    rng = np.random.default_rng(0)
    rng.shuffle(candidates)
    print("candidates", {k: sum(e["kind"] == k for e in candidates) for k in ("start", "turn")}, flush=True)
    data = []
    for e in candidates:
        with np.load(source / "clips" / (e["source"] + ".npz")) as z:
            data.append(prefix(z, e, q0))
    checks = check_feet(data, robot)
    for e, d, c in zip(candidates, data, checks):
        key = e["kind"]
        if (
            len(bank[key]) >= 256
            or c["gap_min"] < -0.004
            or c["gap_support_max"] > 0.005
            or c["max_step"] > 0.012
            or c["max_joint"] > 0.10
            or c["max_angle"] > 0.06
        ):
            continue
        stem = f"zz_h_{key}_{len(bank[key]):04d}"
        path = dest / "clips" / (stem + ".npz")
        np.savez(path, **d)
        assert not d["goal_valid"][:WAIT].any() and d["goal_valid"][WAIT:].all()
        assert np.allclose(d["joint_pos"][WAIT - 25], q0)
        with np.load(source / "clips" / (e["source"] + ".npz")) as orig:
            for k in ("body_pos_w", "body_quat_w", "joint_pos", "goal_valid", "goal_xy"):
                assert np.array_equal(d[k][WAIT:], orig[k][e["t"] : e["t"] + ACTIVE])
        src = next(r for r in idx["clips"] if Path(r["file"]).stem == e["source"])
        row = {
            "file": "clips/" + path.name,
            "bytes": path.stat().st_size,
            "sha256": sha(path),
            "source_sha256": src["sha256"],
            "category": "flat",
            "index": len(idx["clips"]),
            "frames": WAIT + ACTIVE,
        }
        idx["clips"].append(row)
        terrain[stem] = []
        idx["coverage"]["flat"] += 1
        idx["total_frames"] += WAIT + ACTIVE
        bank[key].append(dict(name=stem, **e, **c))
    for k in ("start", "turn"):
        rows = bank[k]
        print(
            k,
            len(rows),
            "bearing",
            np.histogram([x["angle"] for x in rows], bins=np.linspace(-np.pi, np.pi, 9))[0],
            "distance",
            np.round(np.percentile([x["distance"] for x in rows], [0, 50, 100]), 3),
        )
        print(
            "limits",
            {key: round((min if key == "gap_min" else max)(x[key] for x in rows), 5) for key in checks[0]},
        )
        assert len(rows) >= 100 and min(x["angle"] for x in rows) < 0 < max(x["angle"] for x in rows)
    print("walk, stop, hold", *[sum(map(len, bank[k].values())) for k in ("walk", "stop")], len(bank["hold"]))
    idx["num_clips"] = len(idx["clips"])
    idx["hours"] = idx["total_frames"] / 50 / 3600
    idx["terrain_sha256"] = save_json(dest / "clips/terrain.json", terrain)
    idx["h_base_sha256"] = SOURCE
    idx["h_bank_sha256"] = save_json(dest / "h_windows.json", bank)
    print(idx["coverage"], idx["total_frames"], save_json(dest / "index.json", idx))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--link-only", action="store_true", help="Resolve unchanged G3 files on the shared mount")
    a = parser.parse_args()
    if a.link_only:
        source_clips(a.source, a.destination)
    else:
        build(a.source, a.destination)
