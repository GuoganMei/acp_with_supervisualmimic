"""Test Stage 3 goal distributions with CPU MuJoCo and a frozen contact-only policy.

Unlike eval_acp_tasks.py --suite free, this test derives the three-axis stick command
from a target pose. Results quantify goal reaching and must be reported separately.
"""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import torch

from acp_play import Player
from play_physics import build_model
from partymimic.acp.geometry import geom_groups
from partymimic.acp.goals import Goals, STAND, TIMEOUT, TYPES, goal_command, goal_failure
from partymimic.acp.hindsight import qualify_goal
from partymimic.terrain import PARK

if __package__:
    from .eval_acp_tasks import frozen_planner
else:
    from eval_acp_tasks import frozen_planner


def aligned(boxes, route, yaw):
    """Express a whole procedural tile, start pose and goal in the obstacle's axes.

    This is a rigid world-frame change. MuJoCo and the height sampler both use the
    same axis-aligned geometry. All boxes generated for one tile share a heading.
    """
    boxes = boxes[boxes[:, 2] > -9].clone()
    if not len(boxes):
        return boxes, route, yaw
    angle = boxes[0, 6].clone()
    assert (boxes[:, 6] == angle).all()
    c, s = angle.cos(), angle.sin()
    rot = torch.stack((torch.stack((c, -s)), torch.stack((s, c))))
    boxes[:, :2] = boxes[:, :2] @ rot
    boxes[:, 6] = 0
    target = route.clone()
    target[:2] = route[:2] @ rot
    target[3] -= angle
    return boxes, target, yaw-angle


def scenarios(levels, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        # Keep each level identical when extracting a subset for regression.
        worlds = Goals(60, "cpu")
        worlds.level.copy_(torch.arange(10).repeat_interleave(6))
        boxes, route, yaw = worlds.draw()
        height = STAND + .025 * torch.rand(len(yaw))
        jitter = .04 * (2 * torch.rand(len(yaw), 27) - 1)
    for i in torch.where(worlds.is_goal)[0].tolist():
        if int(worlds.level[i]) not in levels:
            continue
        geometry, target, angle = aligned(boxes[i], route[i], yaw[i])
        yield int(worlds.level[i]), geometry, target, float(angle), float(height[i]), jitter[i].numpy()


def reset_scenario(p, boxes, yaw, height, jitter):
    # Preserve Player.step down to every physics substep. Use static terrain
    # here and leave Play's optional mocap prop parked below the floor.
    p.model = build_model(p.robot, [(b[:3].tolist(), b[3:6].tolist()) for b in boxes], acp_box=True)
    p.groups = geom_groups(p.model)
    p.data = mj.MjData(p.model)
    p.scene_box = torch.tensor([PARK], dtype=torch.float32)
    p.reset(0)
    p.scene_box = boxes[None] if len(boxes) else p.scene_box[:, None]
    p.data.qpos[2] = height
    p.data.qpos[3:7] = (np.cos(yaw/2), 0., 0., np.sin(yaw/2))
    p.data.qpos[7:] += jitter
    p.data.ctrl[:] = p.data.qpos[7:]
    mj.mj_forward(p.model, p.data)


def reach(p, level, boxes, target, yaw, height, jitter):
    reset_scenario(p, boxes, yaw, height, jitter)
    best = float("inf")
    hit, upper_palm, cleared, settled = None, 0, False, 0
    kind = TYPES[int(target[5])]
    for tick in range(1, TIMEOUT+1):
        cmd = target[:2].numpy() if p.xy_goal else goal_command(p.state(), target[None])[0].numpy()
        if not p.step(cmd):
            raise RuntimeError("Unexpected reset during goal rollout")
        state = p.state()
        delta = target[:3] - state[0][0]
        distance = delta[:2].norm()
        dz = delta[2]
        if abs(dz) < .1:
            best = min(best, float(distance))
        inside = bool(qualify_goal(distance, dz))
        if inside and hit is None:
            hit = tick
        settled = settled + 1 if inside and state[1][0, 2, 2] > .75 else 0
        if kind == "box":
            b = boxes[0]
            over = ((state[0][0, :2]-b[:2]).abs() < b[3:5]).all()
            cleared |= bool(over and state[0][0, 2] > b[2]+b[5]+.57)
            upper_palm += int(((p.load_n[4:6] > 1) & (abs(p.actual[4:6, 2]-float(2*b[2])) < .04)).any())
        fall = bool(goal_failure(state, p.scene_box, False)[0])
        if fall:
            break
    return dict(terrain=kind, level=level, yaw=yaw, target=target.tolist(), boxes=boxes.tolist(),
                end=p.data.qpos[:3].tolist(), ticks=tick, fell=fall, goal_tick=hit, settled_ticks=settled,
                palm_ticks=upper_palm, over_box=cleared if kind == "box" else None,
                best_m=best if np.isfinite(best) else None, finished=bool(hit and not fall),
                passed=bool(not fall and settled >= 20 and (kind != "box" or cleared)))


def summarize(trials):
    summary = {}
    for kind in TYPES:
        group = [row for row in trials if row["terrain"] == kind]
        summary[kind] = dict(count=len(group), reached=sum(row["goal_tick"] is not None for row in group),
                             finished=sum(row["finished"] for row in group), passed=sum(row["passed"] for row in group))
    return summary


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ckpt", type=Path)
    parser.add_argument("--stage2-planner", type=Path, help="Ablation only, replace the Stage 3 contact planner")
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, default=2719)
    seeds.add_argument("--seeds", type=int, nargs="+", help="Repeated trials, one fixed set of levels per seed")
    parser.add_argument("--levels", nargs="+", type=int, choices=range(10), default=list(range(10)))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.seeds and len(set(args.seeds)) != len(args.seeds):
        parser.error("duplicate seeds would double-count the same physical trials")
    torch.set_num_threads(1)
    p = Player(SimpleNamespace(ckpt=args.ckpt, clips=None, terrain="flat", start_frame=0, acp_free=True,
                               acp_encoder="contact", clip=None))
    comparison = frozen_planner(p, args.stage2_planner)
    trials = []
    for seed in args.seeds or [args.seed]:
        for scenario in scenarios(args.levels, seed):
            trial = reach(p, *scenario)
            if args.seeds:
                trial["seed"] = seed
            trials.append(trial)
            print(seed, trial["level"], trial["terrain"], trial["finished"], trial["passed"], trial["best_m"], flush=True)
    summary = summarize(trials)
    report = dict(checkpoint=args.ckpt.name, sha256=hashlib.sha256(args.ckpt.read_bytes()).hexdigest(),
                  stage=p.stage, iteration=p.iteration, summary=summary, trials=trials, **comparison)
    if args.seeds:
        report["seeds"] = args.seeds
        report["by_level"] = {level: summarize([row for row in trials if row["level"] == level])
                              for level in sorted(set(args.levels))}
    else:
        report["seed"] = args.seed
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(summary)


if __name__ == "__main__":
    main()
