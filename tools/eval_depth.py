"""Closed-loop T3 ascent trials with the exact joystick, D435 delay and plant used in Play."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motion_matching.depth_policy import DepthStep, depth_pad, drive_time
from motion_matching.play_world import stairs
from partymimic.terrain import PARK


class EvaluationStep(DepthStep):
    """Optional training-action ablation. Play and exported models stay deterministic."""

    noise_std = 0.0

    def set_action_noise(self, std, seed):
        self.noise_std = std
        self.generator = torch.Generator().manual_seed(seed)

    def _infer(self, history, command, rotation):
        action = super()._infer(history, command, rotation)
        if self.noise_std:
            # The parent clips this action, executes it and puts it into the next observation.
            action = action + self.noise_std * torch.randn(
                action.shape, dtype=action.dtype, generator=self.generator
            )
        return action


class FlatImage(EvaluationStep):
    """Camera ablation. Simulate level ground at fixed nominal pelvis height, preserving orientation."""

    def _sense(self, pos, rotation):
        pos = pos.clone()
        pos[2] = 0.835
        image = self.sensor.render(pos[None], rotation[None], torch.tensor([[PARK]]))
        return image, (pos + rotation @ self.sensor.offset, rotation)


def contacts(step, geoms, feet):
    """Classify loaded contacts from mj_contactForce, valid for either friction-cone solver."""
    d = step.data
    forces = np.empty(6)
    support, strikes = {}, set()
    for n, c in enumerate(d.contact):
        i, j = c.geom
        stair = geoms.get(i) if j in feet else geoms.get(j) if i in feet else None
        if stair is None or c.efc_address < 0:
            continue
        mj.mj_contactForce(step.model, d, n, forces)
        if forces[0] <= 0:
            continue
        (cx, cy, cz), (hx, hy, hz) = step.boxes[stair]
        x, y, z = c.pos
        front = x - (cx - hx)
        if abs(c.frame[0]) > 0.8 and abs(front) < 0.025 and forces[0] >= 5:
            strikes.add(stair)
        if (
            abs(c.frame[2]) > 0.8
            and abs(x - cx) <= hx + 0.005
            and abs(y - cy) <= hy
            and abs(z - cz - hz) < 0.025
        ):
            # The centre of pressure is less sensitive to the number of sole capsules.
            total, moment = support.get(stair, (0.0, 0.0))
            support[stair] = total + forces[0], moment + forces[0] * front
    return {
        i: moment / total for i, (total, moment) in support.items() if total > 5
    }, strikes


def trial(step, speed, start_x=0.0, *, drive_seconds=None, hold=2.0):
    duration = drive_time(speed, drive_seconds)
    step.spawn = (start_x, 0.0, 0.0)
    step.reset()
    boxes = step.boxes
    feet = set(step.feet)
    geoms = {step.model.geom(f"step_{j}").id: j for j in range(len(boxes))}
    support_ticks = np.zeros(len(boxes), dtype=int)
    strike_ticks = np.zeros(len(boxes), dtype=int)
    touchdown = [None] * len(boxes)
    if boxes:
        (cx, _, cz), (hx, _, hz) = boxes[-1]
        landing, elevation = cx - hx, cz + hz
        bottom = boxes[0][0][0] - boxes[0][1][0]
        margin = min(size[1] for _, size in boxes) - 0.15
    else:
        landing, elevation, bottom, margin = start_x + 3.5, 0.0, start_x, np.inf
    positions, on_top, upright, measured = [], [], [], []
    end = round((1 + duration + hold) * 50)
    for i in range(end):
        q, _ = step(depth_pad(i, speed, duration))
        positions.append(q[:3])
        measured.append(step.speeds[-1])
        support, strikes = contacts(step, geoms, feet)
        for idx, offset in support.items():
            support_ticks[idx] += 1
            if touchdown[idx] is None:
                touchdown[idx] = float(offset)
        for idx in strikes:
            strike_ticks[idx] += 1
        upright.append(1 - 2 * (q[4:6] @ q[4:6]))
        on_top.append(
            q[0] > landing + 0.28
            and abs(q[1]) < margin
            and q[2] > elevation + 0.63
            and upright[-1] > 0.65
        )
        if step.fallen:
            break
    xyz = np.array(positions)
    x, y, z = xyz.T
    flight = (x >= bottom - 0.2) & (x <= landing + 0.3)
    deviation = float(np.max(np.abs(y[flight]), initial=0))
    treads = np.flatnonzero(support_ticks >= 2) + 1
    finished = bool(not step.fallen and len(x) == end and all(on_top[-50:]))
    supported = bool(
        not boxes or (len(boxes) in treads and len(treads) >= min(3, len(boxes)))
    )
    success = bool(finished and deviation < margin and supported)
    stop = round((1 + duration) * 50)
    moving = np.asarray(measured[50:stop])
    steady = (
        None
        if len(measured) < stop or not len(moving)
        else moving[len(moving) // 2 :].mean(0).tolist()
    )
    return {
        "speed": speed,
        "steady_velocity": steady,
        "yaw_at_stop_deg": float(
            np.rad2deg(np.sum(np.asarray(measured[:stop])[:, 2]) * 0.02)
        ),
        "start_x": start_x,
        "drive_seconds": duration,
        "hold_seconds": hold,
        "success": success,
        "fell": bool(step.fallen),
        "crossed": any(bool(a) for a in on_top),
        "time_s": round(len(x) * 0.02, 3),
        "max_x": float(x.max()),
        "max_z": float(z.max()),
        "final_xyz": xyz[-1].tolist(),
        "max_lateral_on_stairs_m": deviation,
        "treads": treads.tolist(),
        "support_ticks": support_ticks.tolist(),
        "touchdown_from_riser_m": touchdown,
        "riser_strike_ticks": strike_ticks.tolist(),
        "first_tread_contact": bool(1 in treads),
        "all_treads": bool(len(boxes) > 0 and len(treads) == len(boxes)),
        "arrival_s": next(
            (round((k + 1) * 0.02, 3) for k, ok in enumerate(on_top) if ok), None
        ),
        "last_second_drift_m": float(
            np.linalg.norm(xyz[-1, :2] - xyz[max(0, len(x) - 51), :2])
        ),
        "final_velocity": step.measured.tolist(),
    }


def evaluate(
    checkpoint,
    terrains,
    speeds,
    starts,
    drive_seconds,
    hold,
    heading_hold,
    flat_image,
    output,
    action_noise=0.0,
    seed=0,
):
    start = FlatImage if flat_image else EvaluationStep
    step = start(checkpoint, heading_hold=heading_hold)
    if action_noise:
        print(f"Diagnostic only | action noise std {action_noise} | seed {seed}")
    results = []
    for terrain in terrains:
        step.set_terrain(stairs(terrain))
        for x in starts:
            for speed in speeds:
                # Identical inputs get identical noise across groups, even if an earlier
                # trial terminated early or the sweep order changed.
                key = f"{seed}/{terrain}/{x:.9g}/{speed:.9g}".encode()
                trial_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
                step.set_action_noise(action_noise, trial_seed)
                r = trial(step, speed, x, drive_seconds=drive_seconds, hold=hold)
                r["terrain"] = terrain
                if action_noise:
                    r["action_seed"] = trial_seed
                results.append(r)
                state = "OK" if r["success"] else "FALL" if r["fell"] else "MISS"
                end = np.array(r["final_xyz"]).round(2)
                print(
                    f"{terrain:>4} start={x:+.2f} cmd={speed:.2f}  {state:>4}  t={r['time_s']:.2f} "
                    f"end={end}  steps={r['treads']} drift={r['last_second_drift_m']:.2f}",
                    flush=True,
                )
    summary = {
        "checkpoint": str(checkpoint),
        "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "heading_hold": heading_hold,
        "flat_image": flat_image,
        "action_noise": action_noise,
        "seed": seed if action_noise else None,
        "depth_resolution": step.actor.vision.resolution,
        "iteration": step.actor.iteration,
        "successes": sum(r["success"] for r in results),
        "trials": results,
    }
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"{summary['successes']}/{len(results)} completed with final hold")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument(
        "--terrains",
        nargs="+",
        choices=("flat", "up10", "up15", "up18"),
        default=["up10", "up15", "up18"],
    )
    p.add_argument("--speeds", type=float, nargs="+", default=[0.45, 0.65, 0.8, 1.0])
    p.add_argument("--starts", type=float, nargs="+", default=[0.0])
    p.add_argument("--drive-seconds", type=float)
    p.add_argument(
        "--hold",
        type=float,
        default=2.0,
        help="Seconds of neutral stick after walking (at least 1)",
    )
    p.add_argument("--heading-hold", action="store_true")
    p.add_argument(
        "--action-noise",
        type=float,
        default=0.0,
        help="Diagnostic only. Gaussian std before clipping in policy action units (Play uses zero)",
    )
    p.add_argument(
        "--seed", type=int, default=0, help="Seed for the action-noise ablation"
    )
    p.add_argument(
        "--flat-image",
        action="store_true",
        help="Ablation: show a flat D435 image on the same stairs",
    )
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if not 0 <= args.action_noise < np.inf:
        p.error("Action noise must be finite and nonnegative")
    if (
        not all(0.2 <= v <= 2.0 for v in args.speeds)
        or not 1 <= args.hold < np.inf
        or not np.isfinite(args.starts).all()
        or (args.drive_seconds is not None and not 0 < args.drive_seconds < np.inf)
    ):
        p.error(
            "Use finite start positions, 0.2..2 m/s, positive durations and at least 1 s of hold"
        )
    evaluate(**vars(args))
