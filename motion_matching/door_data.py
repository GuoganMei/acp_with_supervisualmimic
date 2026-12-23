"""Splice blind-MM walks to the T3 right-hand door push in the fixed hinge frame."""

import argparse
import json
import platform
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import mujoco as mj
import numpy as np

from box58_data import blend, features, match, mm, rot, transform
from box58_fk import Geometry, MODEL
from partymimic import door
from velocity_data import HERE, SDK, PACKAGE, joint_order, sha256


def read_skill(path, names):
    with np.load(path, allow_pickle=False) as x:
        assert x["joint_names"].tolist() == names and x["fps"].item() == 50
        assert x["body_names"][0] == "pelvis"
        np.testing.assert_allclose(x["root_pos_w"], x["body_pos_w"][:, 0])
        np.testing.assert_allclose(x["root_quat_w"], x["body_quat_w"][:, 0])
        np.testing.assert_allclose(x["door_hinge_pos_w"], door.HINGE)
        np.testing.assert_allclose(x["door_hinge_axis_w"], [0, 0, 1])
        np.testing.assert_allclose(x["door_panel_size_m"], [0.03, 1, 2])
        np.testing.assert_allclose(x["door_limits_rad"], [0, door.LIMIT])
        np.testing.assert_allclose(
            [
                x["door_mass_kg"],
                x["door_damping_Nm_s_per_rad"],
                x["door_stiffness_Nm_per_rad"],
            ],
            [6.4, door.DAMPING, door.STIFFNESS],
        )
        for k in ("time_s", "angle_rad", "angular_velocity_rad_s", "bar_normal_N"):
            key = "door_" + k if k != "time_s" else k
            np.testing.assert_allclose(x[key], x["door_raw_" + k][::20])
        q = np.c_[x["root_pos_w"], x["root_quat_w"], x["joint_pos"]].astype(float)
        hinge = np.c_[x["door_angle_rad"], x["door_angular_velocity_rad_s"]].astype("f")
        assert np.isfinite(q).all() and np.isfinite(hinge).all()
        np.testing.assert_allclose(np.linalg.norm(q[:, 3:7], axis=1), 1, atol=1e-6)
        import torch

        obb = door.boxes(torch.from_numpy(hinge[:, 0])).numpy()
        np.testing.assert_allclose(
            obb[:, :, :3],
            np.stack((x["door_pos_w"], x["door_bar_pos_w"]), 1),
            atol=1e-6,
        )
        contacts = x["door_bar_contact"]
        assert np.array_equal(contacts, x["door_bar_normal_N"] > 0)
        assert np.flatnonzero(contacts)[[0, -1]].tolist() == [61, 95]
        return q, hinge, contacts


class Audit:
    def __init__(self):
        spec = mj.MjSpec.from_file(str(MODEL))
        door.add_to_spec(spec)
        self.model = m = spec.compile()
        self.data = mj.MjData(m)
        self.ids = np.array(
            [i for i in range(m.ngeom) if m.geom(i).name.endswith("_collision")]
        )
        self.hand = list(self.ids).index(m.geom("right_wrist_roll_link_collision").id)
        self.foot = np.array(["_foot" in m.geom(i).name for i in self.ids])
        self.targets = [m.geom("door_" + key).id for key in ("panel", "bar")]

    def align_bar(self, q, hinge, contact):
        """Account for the smaller T3 wrist capsule vs the demonstration mesh."""
        from scipy.optimize import least_squares
        from scipy.ndimage import gaussian_filter1d

        m, d = self.model, self.data
        delta = np.zeros((len(q), 7))
        for i in np.flatnonzero(contact):
            d.qpos[:34] = q[i]
            d.qpos[-1] = hinge[i, 0]

            def residual(offset):
                d.qpos[27:34] = q[i, 27:34] + offset
                mj.mj_fwdPosition(m, d)
                gap = mj.mj_geomDistance(
                    m, d, int(self.ids[self.hand]), self.targets[1], 0.15, None
                )
                return np.r_[gap + 0.001, 0.025 * offset]

            if residual(np.zeros(7))[0] > 0.004:
                delta[i] = least_squares(residual, np.zeros(7), bounds=(-0.08, 0.08)).x
        out = q.copy()
        out[:, 27:34] += gaussian_filter1d(delta, 0.95, axis=0)
        assert (out[:, 27:34] >= m.jnt_range[21:28, 0]).all() and (
            out[:, 27:34] <= m.jnt_range[21:28, 1]
        ).all()
        return out

    def check(self, q, hinge, contact, info):
        m, d, ids = self.model, self.data, self.ids
        a, b, n = info["entry"], info["exit"], info["half_window"]
        if (
            not np.isfinite(q).all()
            or np.max(np.abs(np.linalg.norm(q[:, 3:7], axis=1) - 1)) > 1e-5
        ):
            return "pose"
        if (
            q[:a, 0].max() >= 2
            or q[b:, 0].min() < 2.68
            or q[-1, 0] < 3.8
            or q[0, 0] > 0.95
            or np.max(np.abs(q[np.abs(q[:, 0] - 2.24) < 0.15, 1])) > 0.28
        ):
            return "progress"
        dp = np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1)
        dr = np.linalg.norm((rot(q[1:]) * rot(q[:-1]).inv()).as_rotvec(), axis=1)
        dj = abs(np.diff(q[:, 7:], axis=0)).max(1)
        joins = np.r_[a - n - 1 : a + n + 1, b - n - 1 : b + n + 1]
        if dp.max() > 0.105 or dr.max() > 0.32 or dj.max() > 0.28:
            return "jump"
        if dp[joins].max() > 0.06 or dr[joins].max() > 0.15 or dj[joins].max() > 0.16:
            return "seam"
        size = m.geom_size[ids]
        gaps = np.full((len(q), 2, len(ids)), 0.15)
        floor = np.empty((len(q), len(ids)))
        for i, pose in enumerate(q):
            d.qpos[:34] = pose
            d.qpos[-1] = hinge[i, 0]
            mj.mj_fwdPosition(m, d)
            floor[i] = (
                d.geom_xpos[ids, 2] - size[:, 0] - size[:, 1] * abs(d.geom_xmat[ids, 8])
            )
            for j, target in enumerate(self.targets):
                # A bounding sphere test before exact signed capsule distances.
                near = np.where(
                    np.linalg.norm(d.geom_xpos[ids] - d.geom_xpos[target], axis=1)
                    < m.geom_rbound[ids] + m.geom_rbound[target] + 0.03
                )[0]
                for k in near:
                    gaps[i, j, k] = mj.mj_geomDistance(
                        m, d, int(ids[k]), target, 0.15, None
                    )
        sole = floor[:, self.foot].min(axis=1)
        if floor.min() < -0.015:
            return "floor"
        if max(sole[a - n : a + n].max(), sole[b - n : b + n].max()) > 0.045:
            return "foot"
        hand = gaps[:, 1, self.hand]
        other = np.delete(gaps[:, 1], self.hand, axis=1)
        if gaps[:, 0].min() < -0.001 or other.min() < -0.001 or hand.min() < -0.01:
            return "penetration"
        near = int((abs(hand[contact]) < 0.006).sum())
        if near < 12 or hand.min() >= 0:
            return "contact"
        info.update(
            floor_min=float(floor.min()),
            panel_min=float(gaps[:, 0].min()),
            bar_min=float(hand.min()),
            hand_frames=near,
            join_xyz=float(dp[joins].max()),
            join_rad=float(dj[joins].max()),
            join_rotation=float(dr[joins].max()),
        )
        return "ok"


def scenario(proc, order, g, skill, feat, hinge, contact, k):
    speed = (0.35, 0.45, 0.55, 0.65, 0.75, 0.8, 0.85, 0.95, 1.05, 1.15)[k % 10]
    turn = [0.0, 0.45, -0.45, 0.8, -0.8, 0.25, -0.25][k // 10 % 7]
    duration = [45, 70, 95, 55][k // 70 % 4]
    cmd = np.zeros((215 + duration, 3), "f")
    cmd[45:, 0] = speed
    cmd[75 : 75 + duration, 2] = turn
    pre, u = mm(proc, order, cmd)
    cmd = np.zeros((243, 3), "f")
    cmd[40:180, 0] = speed
    post, v = mm(proc, order, cmd)
    n = 13
    a, e, cin = match(
        features(g, pre),
        feat,
        np.arange(len(pre) - 69, len(pre) - 15),
        np.arange(19, 45),
    )
    f, p, cout = match(feat, features(g, post), np.arange(157, 193), np.arange(56, 122))
    if max(cin, cout) > 1.25:
        return "match"
    # A shared rigid transform of robot and hinge is immaterial. Keep the hinge fixed.
    pre = transform(pre, pre[a], skill[e])
    post = transform(post, post[p], skill[f])
    b = a + f - e
    q = blend(blend(pre, skill, a, e, n), post, b, p, n)
    q[1:, 3:7] *= np.cumprod(np.where((q[1:, 3:7] * q[:-1, 3:7]).sum(1) < 0, -1, 1))[
        :, None
    ]
    cmd = np.vstack([u[:a], np.repeat(u[a : a + 1], f - e, axis=0), v[p:]])
    assert (cmd[a - n : b + n] == u[a]).all() and u[a, 0] > 0 and not u[a, 1:].any()
    assert len(q) == len(cmd) and np.isfinite(cmd).all()
    t = np.arange(len(q)) - a + e
    assert t[-1] < len(hinge)
    t = t.clip(0)
    info = dict(
        entry=a,
        exit=b,
        half_window=n,
        skill_start=e,
        skill_end=f,
        post_start=p,
        speed=float(u[a, 0]),
        turn=turn,
        duration=duration,
        entry_cost=cin,
        exit_cost=cout,
    )
    return q.astype("f"), cmd, hinge[t], contact[t], info


def build(src, path, out, count):
    clips = out / "clips"
    clips.mkdir(parents=True)
    meta = json.loads((src / "index.json").read_text())
    assert meta["group"] == "box58_mm" and meta["package"] == PACKAGE
    rows = [r for r in meta["clips"] if r["command_source"] == "mmr_control.cmd"]
    assert len(rows) == 640
    mapping = {}
    for row in rows:
        file = src / row["file"]
        assert sha256(file) == row["sha256"] == row["source_sha256"]
        (clips / file.name).write_bytes(file.read_bytes())
        mapping[file.stem] = []
    names = meta["joint_names"]
    skill, hinge, contact = read_skill(path, names)
    audit, g = Audit(), Geometry()
    skill = audit.align_bar(skill, hinge, contact)
    feat = features(g, skill)
    reports, rejected, seen = {}, Counter(), set()
    lib = SDK / "lib" / f"{platform.machine()}-linux-gnu" / "libmmr_core.a"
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
            for k in range(count):
                if k % 20 == 0:
                    print(k, len(reports), rejected, flush=True)
                sample = scenario(proc, order, g, skill, feat, hinge, contact, k)
                if isinstance(sample, str):
                    rejected[sample] += 1
                    continue
                q, cmd, h, c, info = sample
                if q.tobytes() in seen:
                    rejected["duplicate"] += 1
                    continue
                seen.add(q.tobytes())
                result = audit.check(q, h, c, info)
                if result != "ok":
                    rejected[result] += 1
                    continue
                file = clips / f"door_mm_{k:03d}.npz"
                np.savez(
                    file,
                    joint_pos=q[:, 7:],
                    body_pos_w=q[:, None, :3],
                    body_quat_w=q[:, None, 3:7],
                    velocity_command=cmd,
                    door_state=h,
                    door_bar_contact=c,
                    fps=np.array([50], "f"),
                    joint_names=names,
                )
                rows.append(
                    dict(
                        file=f"clips/{file.name}",
                        index=len(rows),
                        bytes=file.stat().st_size,
                        sha256=sha256(file),
                        frames=len(q),
                        category="door",
                        command_source="blind_mm_hold",
                    )
                )
                mapping[file.stem] = door.CLOSED
                reports[file.stem] = info
            proc.stdin.close()
            assert proc.wait() == 0
    print("accepted", len(reports), rejected)
    assert len(reports) >= 40
    report = dict(
        rejected=dict(rejected),
        passed=len(reports),
        candidates=count,
        details=reports,
        source_index=sha256(src / "index.json"),
        source_motion=sha256(path),
        runtime_package=PACKAGE,
    )
    (out / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    geom = clips / "terrain.json"
    geom.write_text(json.dumps(mapping, sort_keys=True, allow_nan=False))
    frames = sum(r["frames"] for r in rows)
    meta.pop("archive_sha256", None)
    meta.update(
        group="door_mm",
        clips=rows,
        num_clips=len(rows),
        total_frames=frames,
        hours=frames / 180000,
        bytes=sum(r["bytes"] for r in rows),
        terrain_sha256=sha256(geom),
        audit_sha256=sha256(out / "audit.json"),
        coverage={"flat_clips": 640, "door": len(reports)},
    )
    (out / "index.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
    print(sha256(out / "index.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("src", "path", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--count", type=int, default=280)
    build(**vars(p.parse_args()))
