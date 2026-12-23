"""T3 V4 single-obstacle scenarios, blind MM approach and departure at 50 Hz."""

import argparse
import json
import platform
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from box58_fk import Geometry
from scipy.spatial.transform import Rotation
from velocity_data import HERE, PACKAGE, SDK, joint_order, replay, sha256, unpack_poses


def rot(q):
    return Rotation.from_quat(q[..., [4, 5, 6, 3]])


def yaw(q):
    r = rot(q).as_matrix()
    return np.arctan2(r[..., 1, 0], r[..., 0, 0])


def transform(q, anchor, target, box=None):
    angle = yaw(target) - yaw(anchor)
    r = Rotation.from_rotvec([0, 0, angle])
    offset = target[:3] - r.apply(anchor[:3])
    offset[2] = 0
    out = q.copy()
    out[:, :3] = r.apply(q[:, :3]) + offset
    out[:, 3:7] = (r * rot(q)).as_quat()[:, [3, 0, 1, 2]]
    if box is not None:
        box[:3] = r.apply(box[:3]) + offset
        box[6] += angle
    return out


def features(g, q):
    feet = []
    for x in q:
        g.update(x)
        feet.append(g.d.xpos[g.feet].copy())
    inv = Rotation.from_euler("z", -yaw(q)[:, None])
    f = [
        inv.apply(np.gradient(q[:, :3], 0.02, axis=0)) * 0.23,
        q[:, 7:19] * 0.18,
        q[:, 19:] * 0.06,
    ]
    for foot in np.array(feet).transpose(1, 0, 2):
        f.extend(
            [
                inv.apply(foot - q[:, :3]) * 2,
                inv.apply(np.gradient(foot, 0.02, axis=0)) * 0.13,
            ]
        )
    return np.column_stack(f)


def match(a, b, ia, ib):
    cost = np.linalg.norm(a[ia, None] - b[ib], axis=2)
    u, v = np.unravel_index(cost.argmin(), cost.shape)
    return int(ia[u]), int(ib[v]), float(cost[u, v])


def blend(a, b, i, j, n):
    # Overlap on both sides of the matched pose. Quintic easing has zero endpoint acceleration.
    x, y = a[i - n : i + n + 1], b[j - n : j + n + 1]
    t = np.linspace(0, 1, len(x))[:, None]
    w = t**3 * (10 - 15 * t + 6 * t * t)
    z = x + (y - x) * w
    r = rot(x)
    z[:, 3:7] = (
        r * Rotation.from_rotvec((r.inv() * rot(y)).as_rotvec() * w)
    ).as_quat()[:, [3, 0, 1, 2]]
    return np.vstack([a[: i - n], z, b[j + n + 1 :]])


def mm(proc, order, cmd):
    rows = replay(proc, cmd, velocity=True)
    np.testing.assert_array_equal(rows[:, -7:-4], cmd)
    pos, quat, joints, _ = unpack_poses(rows[:, :-7], order)
    return np.column_stack([pos, quat, joints]), rows[:, -7:-4].astype("f")


def scenario(proc, order, g, skill, b, feat, i, k):
    scale = 1 + i // 2
    speed = [0.45, 0.8, 1.15][scale - 1] + [-0.1, 0, 0.1, 0.2][k % 4]
    turn = np.deg2rad([0, 45, -45, 90, -90][(k // 4) % 5])
    duration = [20, 40, 65, 85, 100][(k // 20 + k % 4) % 5]
    cmd = np.zeros((50 + 50 + duration + 110, 3), "f")
    cmd[50:, 0] = speed
    cmd[100 : 100 + duration, 2] = turn
    pre, u = mm(proc, order, cmd)
    cmd = np.zeros((260, 3), "f")
    cmd[45:190, 0] = speed
    post, v = mm(proc, order, cmd)
    # Annotated V4 walking lead-in and recovery after landing, normalized by source speed.
    n = 13
    a, e, cin = match(
        features(g, pre),
        feat,
        np.arange(len(pre) - 65, len(pre) - 15),
        np.arange(75 // scale, 139 // scale),
    )
    f, p, cout = match(
        feat,
        features(g, post),
        np.arange(578 // scale, len(skill)),
        np.arange(45 + n, 115),
    )
    box = np.array(b)
    mid = transform(skill, skill[e], pre[a], box)
    post = transform(post, post[p], mid[f])
    mid = np.vstack([mid, np.repeat(mid[-1:], n, axis=0)])
    end = a + f - e
    q = blend(blend(pre, mid, a, e, n), post, end, p, n)
    q[1:, 3:7] *= np.cumprod(np.where((q[1:, 3:7] * q[:-1, 3:7]).sum(1) < 0, -1, 1))[
        :, None
    ]
    cmd = np.vstack([u[:a], np.repeat(u[a : a + 1], f - e, axis=0), v[p:]])
    assert (
        len(q) == len(cmd)
        and np.all(cmd[a - n : end + n] == u[a])
        and u[a, 0] > 0
        and not u[a, 1:].any()
    )
    return (
        q,
        cmd,
        box,
        {
            "entry": a,
            "exit": end,
            "skill_start": e,
            "skill_end": f,
            "post_start": p,
            "half_window": n,
            "entry_cost": cin,
            "exit_cost": cout,
            "turn": float(turn),
            "duration": duration,
        },
    )


def check(g, q, cmd, b, info):
    a, f, n = [info[key] for key in ("entry", "exit", "half_window")]
    if not np.isfinite(q).all() or not np.isfinite(cmd).all():
        return "finite"
    rel = Rotation.from_euler("z", -b[6]).apply(q[:, :3] - b[:3])
    sign = np.sign(rel[f, 1])
    forward = rel[:, 1] * sign
    if (
        forward[a] >= -0.47
        or forward[f] <= 0.47
        or forward[-1] < 0.95
        or np.any(forward[:a] > -0.45)
    ):
        return "progress"
    if np.max(abs(rel[abs(forward) < 0.4575, 0])) > 0.74:
        return "edge"
    if max(info["entry_cost"], info["exit_cost"]) > 1.25:
        return "match"
    dr = np.linalg.norm((rot(q[1:]) * rot(q[:-1]).inv()).as_rotvec(), axis=1)
    dp = np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1)
    dj = abs(np.diff(q[:, 7:], axis=0)).max(1)
    if dp.max() > 0.105 or dr.max() > 0.32 or dj.max() > 0.28:
        return "jump"
    joins = np.r_[a - n - 1 : a + n + 1, f - n - 1 : f + n + 1]
    if dp[joins].max() > 0.06 or dr[joins].max() > 0.15 or dj[joins].max() > 0.16:
        return "seam"
    floor, gap = g.distances(q, b)
    if floor.min() < -0.015:
        return "ground_penetration"
    if gap.min() < -0.01:
        return "box_penetration"
    near = gap[:, g.hand].min(1) < 0.025
    top = (gap[:, g.foot].min(1) < 0.025) & (q[:, 2] > 1.15) & (abs(forward) < 0.4575)
    if near.sum() < 8 or top.sum() < 8:
        return "support"
    sole = floor[:, g.foot].min(1)
    if (
        max(sole[a - n : a + n].min(), sole[f - n : f + n].min(), sole[-20:].min())
        > 0.035
    ):
        return "seam_support"
    info.update(
        floor_min=float(floor.min()),
        box_min=float(gap.min()),
        hand_frames=int(near.sum()),
        top_frames=int(top.sum()),
        join_xyz=float(dp[joins].max()),
        join_rad=float(dj[joins].max()),
        join_rotation=float(dr[joins].max()),
        speed=float(cmd[a, 0]),
    )
    return "ok"


def build(src, out, count):
    clips = out / "clips"
    clips.mkdir(parents=True)
    meta = json.loads((src / "index.json").read_text())
    terrain = json.loads((src / "clips/terrain.json").read_text())
    rows = [r for r in meta["clips"] if r["command_source"] == "mmr_control.cmd"]
    assert len(rows) == 640 and meta["group"] == "box58"
    mapping = {}
    for row in rows:
        path = src / row["file"]
        assert not terrain[path.stem] and sha256(path) == row["sha256"]
        (clips / path.name).write_bytes(path.read_bytes())
        mapping[path.stem] = []
    names = meta["joint_names"]
    g = Geometry()
    lib = SDK / "lib" / f"{platform.machine()}-linux-gnu" / "libmmr_core.a"
    rejected = Counter()
    reports = {}
    seen = set()
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "rollout"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O2",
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
        with subprocess.Popen(
            [binary, SDK / "runtime_packages" / PACKAGE, "--velocity"],
            stdin=-1,
            stdout=-1,
        ) as proc:
            order = joint_order(proc.stdout.readline().decode().split(), names)
            for i in range(6):
                path = src / f"clips/box58_v4_{i}.npz"
                with np.load(path) as data:
                    assert data["joint_names"].tolist() == names
                    q = np.c_[
                        data["body_pos_w"][:, 0],
                        data["body_quat_w"][:, 0],
                        data["joint_pos"],
                    ].astype(float)
                b = terrain[path.stem][0]
                skill = g.correct(q, b)
                feat = features(g, skill)
                for k in range(count):
                    q, cmd, box, info = scenario(proc, order, g, skill, b, feat, i, k)
                    q = q.astype("f")
                    outcome = check(g, q, cmd, box, info)
                    if outcome != "ok":
                        rejected[outcome] += 1
                        continue
                    if q.tobytes() in seen:
                        rejected["duplicate"] += 1
                        continue
                    seen.add(q.tobytes())
                    file = clips / f"box58_mm_{i}_{k:03d}.npz"
                    np.savez(
                        file,
                        joint_pos=q[:, 7:],
                        body_pos_w=q[:, None, :3],
                        body_quat_w=q[:, None, 3:7],
                        velocity_command=cmd,
                        fps=np.array([50], "f"),
                        joint_names=names,
                    )
                    rows.append(
                        {
                            "file": f"clips/{file.name}",
                            "index": len(rows),
                            "bytes": file.stat().st_size,
                            "sha256": sha256(file),
                            "frames": len(q),
                            "category": "box58",
                            "command_source": "blind_mm_hold",
                            "source_clip": path.name,
                        }
                    )
                    mapping[file.stem] = [box.tolist()]
                    reports[file.stem] = info
                print(i, len(reports), rejected, flush=True)
            proc.stdin.close()
            assert proc.wait() == 0
    assert len(reports) >= 40
    audit = {
        "rejected": dict(rejected),
        "passed": len(reports),
        "candidates": count * 6,
        "details": reports,
        "source_index": sha256(src / "index.json"),
        "runtime_package": PACKAGE,
    }
    (out / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False))
    geom = clips / "terrain.json"
    geom.write_text(json.dumps(mapping, sort_keys=True, allow_nan=False))
    frames = sum(r["frames"] for r in rows)
    meta["velocity_command"].pop("box_vx")
    meta["velocity_command"]["source"] = "flat_mm_and_blind_mm_hold"
    meta.update(
        group="box58_mm",
        clips=rows,
        num_clips=len(rows),
        total_frames=frames,
        hours=frames / 180000,
        bytes=sum(r["bytes"] for r in rows),
        terrain_sha256=sha256(geom),
        audit_sha256=sha256(out / "audit.json"),
        coverage={"flat_clips": 640, "box58": len(reports)},
    )
    (out / "index.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
    print(sha256(out / "index.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--count", type=int, default=60)
    args = parser.parse_args()
    build(args.src, args.out, args.count)
