"""Paired MuJoCo tests for lookahead vs. clip-final XY. No velocity command synthesis.

Run with PYTHONPATH=src:motion_matching:. and --clips pointing to the XY bundle.
In paired mode the robot starts at the clip's first pose and velocity. Stage 1 still
receives reference contacts. In free mode neither clips nor contacts are provided.
"""

import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from acp_play import Player

if __package__:
    from .acp_gait import flat_gait
else:
    from acp_gait import flat_gait


FIXTURES = Path(__file__).resolve().parents[1] / "configs/acp/eval_cases.json"
TASKS = ("flat", "box", "stairs", "sit")


def cases(player, *, all_boxes=False):
    if player.free:
        # The same single world goal stays active for the entire trial, even after arrival.
        for name, x in (("flat", 4.0), ("box58", 4.25)):
            for y in (0.0, -0.15, 0.15, -0.30, 0.30):
                yield int(name == "box58"), name, [x, y]
        for rise in range(10, 21):
            yield 2, f"stairs_{rise}", [4.65, 0.0]
        yield 3, "sit_chair", [3.05, 0.0]
        return
    fixtures = json.loads(FIXTURES.read_text())
    # Keep the existing obstacle panel. The flat goal library has new filenames.
    flat = [s for s in player.clips[0] if s.startswith("mm__xy_")]
    if len(flat) < 16:
        raise ValueError("Expected the labelled four-task Goal XY library")
    for i in np.linspace(0, len(flat) - 1, 16, dtype=int):
        yield 0, flat[i], None
    for kind in (1, 2):
        names = fixtures[TASKS[kind]]
        if kind == 1 and all_boxes:
            # Keep the fixed panel in its normal order, then append each other box once.
            pool = set(player.clips[kind])
            if not set(names).issubset(pool):
                raise ValueError("Box library is missing fixed evaluation clips")
            names = names + sorted(pool.difference(names))
        for name in names:
            yield kind, name, None
    down = sorted(n for n in player.clips[2] if n.startswith("stairs_down__"))
    for i in np.linspace(0, len(down) - 1, min(14, len(down)), dtype=int):
        yield 2, down[i], None
    if player.dataset_chair is None:
        raise ValueError("Expected a chair reference in the evaluation library")
    yield 3, player.dataset_chair, None


def local_xy(q, box):
    c, s = np.cos(box[6]), np.sin(box[6])
    return (q[:, :2] - box[:2]) @ np.array([[c, -s], [s, c]])


def outcome(kind, boxes, q, loads, centers, *, descending=False):
    """Measure obstacle completion separately from root proximity to the target."""
    tilt = 1 - 2 * np.square(q[:, 4:6]).sum(1)
    upright = tilt > 0.75
    stable = bool((q[:, 2] >= 0.28).all() and (tilt > -0.42).all() and upright[-20:].all())
    result = {"stable": stable}
    if kind == 0:
        return result
    if kind == 1:
        b = np.asarray(boxes[0])
        side, forward = local_xy(q, b).T
        forward *= -np.sign(forward[0])
        over = abs(forward) < b[4]
        high = (q[:, 2] > 1.15) & over
        landed = (forward > b[4] + 0.20) & (q[:, 2] > 0.62) & (q[:, 2] < 1.0)
        crossed = forward[0] < -b[4] and high.any() and (abs(side[over]) < b[3]).all()
        result.update(
            above=bool(high.any()),
            landed=bool(landed[-20:].all()),
            passed=bool(stable and crossed and landed[-20:].all()),
        )
    elif kind == 2 and descending:
        # The dataset always lists boxes from the low tread to the upper landing.
        steps = np.asarray(boxes, dtype=float)
        along = steps[0, :2] - steps[-1, :2]
        along /= np.linalg.norm(along)
        across = np.array([-along[1], along[0]])
        far_edge = steps[0, :2] @ along + steps[0, 3:5] @ abs(along)
        top_edge = steps[-1, :2] @ along + steps[-1, 3:5] @ abs(along)
        distance = q[:, :2] @ along
        inside = abs((q[:, :2] - steps[0, :2]) @ across) < (steps[:, 3:5] @ abs(across)).min()
        crossing = (distance >= top_edge) & (distance <= far_edge)
        on_landing = (abs(local_xy(q[:1], steps[-1])) < steps[-1, 3:5]).all()
        start_high = abs(q[0, 2] - steps[-1, 2] - steps[-1, 5] - .83) < .18
        feet = centers[:, :2]
        loaded = loads[:, :2] > 1
        treads = 0
        for box in steps[:-1]:
            on = (abs(feet[..., :2] - box[:2]) < box[3:5] + .01).all(-1)
            at_height = abs(feet[..., 2] - box[2] - box[5]) < .04
            treads += int((on & at_height & loaded).any(-1).sum() >= 3)
        on_floor = (distance > far_edge) & (abs(q[:, 2] - .83) < .18) & upright
        support = (loaded & (abs(feet[..., 2]) < .04) & (feet[..., :2] @ along > far_edge)).any(-1)
        landed = on_floor[-20:].all() and support[-20:].sum() >= 10
        direct = crossing.any() and inside[crossing].all()
        result.update(treads=treads, landed=bool(landed),
                      passed=bool(stable and on_landing and start_high and direct and treads >= 2 and landed))
    elif kind == 2:
        b = np.asarray(boxes[-1])
        inside = (abs(local_xy(q, b)) < b[3:5]).all(1)
        on_top = inside & (abs(q[:, 2] - b[2] - b[5] - 0.83) < 0.18) & upright
        result.update(top_ticks=int(on_top.sum()), passed=bool(stable and on_top[-20:].all()))
    elif kind == 3:
        b = np.asarray(boxes[0])
        seat = centers[:, 8]
        supported = (
            (loads[:, 8] > 1)
            & (abs(local_xy(seat, b)) < b[3:5] + 0.01).all(1)
            & (abs(seat[:, 2] - b[2] - b[5]) < 0.04)
        )
        result.update(
            seat_ticks=int(supported.sum()),
            final_seat_ticks=int(supported[-20:].sum()),
            passed=bool(stable and supported[-20:].sum() >= 10),
        )
    return result


def rollout(player, point):
    p = player
    n = 750 if p.free else 500 if p.box == 0 else len(p.pose) - 1
    poses, loads, centers = [], [], []
    for _ in range(n):
        if not p.step(point):
            raise RuntimeError(f"Unexpected reset in {p.name}")
        poses.append(p.data.qpos.copy())
        loads.append(p.load_n.copy())
        centers.append(p.actual.copy())
    q, loads, centers = map(np.asarray, (poses, loads, centers))
    if not np.isfinite(q).all():
        raise ValueError(f"Diverged in {p.name}")
    res = outcome(p.box, p.mapping[p.name], q, loads, centers, descending=p.name.startswith("stairs_down__"))
    if not p.free:
        ref = p.pose[1 : n + 1]
        error = np.linalg.norm(q[:, :2] - ref[:, :2], axis=1)
        res.update(
            mean_xy_m=float(error.mean()),
            end_xy_m=float(error[-1]),
            joint_rmse_rad=float(np.sqrt(np.square(q[:, 7:] - ref[:, 7:]).mean())),
        )
    else:
        distance = np.linalg.norm(q[:, :2] - point, axis=1)
        res.update(end_xy_m=float(distance[-1]), goal=point)
        if p.box == 0:
            res["passed"] = bool(res["stable"] and (distance[-20:] < 0.5).all())
    if p.box == 0:
        gait = flat_gait(p, q, centers, loads, expected=None if p.free else ref)
        res.update(slip_m_s=gait["slip_m_s"], cadence_spm=gait["cadence_spm"])
        if not p.free:
            res.update({group + "_rmse_rad": value for group, value in gait["body_rmse_rad"].items()})
            res.update(joint_std_rmse_rad=gait["joint_std_rmse_rad"], mean_pose_rmse_rad=gait["mean_pose_rmse_rad"])
    return res


def summarize(rows):
    output = {}
    for mode, task in sorted({(r["mode"], r["task"]) for r in rows}):
        group = [r for r in rows if r["mode"] == mode and r["task"] == task]
        item = {"count": len(group), "stable": sum(r["stable"] for r in group)}
        if "passed" in group[0]:
            item["passed"] = sum(r["passed"] for r in group)
        for key in ("mean_xy_m", "end_xy_m", "joint_rmse_rad", "slip_m_s", "cadence_spm", "arms_rmse_rad",
                    "legs_rmse_rad", "waist_rmse_rad", "joint_std_rmse_rad", "mean_pose_rmse_rad"):
            data = [r[key] for r in group if r.get(key) is not None]
            if data:
                item[key] = float(np.mean(data))
        output.setdefault(mode, {})[task] = item
    return output


@torch.inference_mode()
def evaluate(ckpt, clips, *, free=False, quick=False, policy="contact", all_boxes=False):
    torch.set_num_threads(1)
    if all_boxes and (free or quick):
        raise ValueError("--all-boxes requires a complete paired evaluation")
    if not free and clips is None:
        raise ValueError("Paired evaluation requires --clips")
    if policy not in ("contact", "reference") or (free and policy == "reference"):
        raise ValueError("The reference policy requires a paired Stage 1 evaluation")
    with contextlib.redirect_stdout(io.StringIO()):
        p = Player(
            SimpleNamespace(
                ckpt=ckpt,
                clips=clips,
                terrain="flat",
                clip=None,
                start_frame=0,
                acp_free=free,
                acp_encoder=policy,
            )
        )
    if not p.xy_goal:
        raise ValueError("Expected a pure XY checkpoint")
    rows = []
    seen = set()
    for kind, name, point in cases(p, all_boxes=all_boxes):
        task = "stairs_down" if name.startswith("stairs_down__") else TASKS[kind]
        if quick and task in seen:
            continue
        seen.add(task)
        p.box, p.index = kind, p.clips[kind].index(name)
        with contextlib.redirect_stdout(io.StringIO()):
            p.load(0)
        row = {"clip": name, "task": task}
        if free:
            rows.append(dict(row, mode="free", **rollout(p, point)))
        else:
            native = rollout(p, None)
            rows.append(dict(row, mode="native", **native))
            if kind:
                # For the endpoint group, native and common inputs are bit-identical.
                endpoint = p.pose[-1, :2]
                if p.terrain_goal == "final":
                    np.testing.assert_array_equal(
                        p.motion.goal_xy_w.numpy(), np.broadcast_to(endpoint, (len(p.pose), 2))
                    )
                    common = native
                else:
                    p.reset(0)
                    common = rollout(p, endpoint)
                rows.append(dict(row, mode="common_final", **common))
    return {
        "stage": p.stage,
        "policy": p.encoder,
        "iteration": p.iteration,
        "terrain_goal": p.terrain_goal,
        "checkpoint": ckpt.name,
        "sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(),
        "quick": quick,
        "summary": summarize(rows),
        "trials": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ckpt", type=Path)
    parser.add_argument("--clips", type=Path)
    parser.add_argument("--free", action="store_true")
    parser.add_argument("--policy", choices=("contact", "reference"), default="contact",
                        help="Select the student or the reference teacher on paired Stage 1 clips")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--all-boxes", action="store_true",
                        help="Extend the paired box panel to every box trajectory in the library")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.ckpt, args.clips, free=args.free, quick=args.quick, policy=args.policy,
                      all_boxes=args.all_boxes)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["summary"], indent=2))
