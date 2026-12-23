"""Evaluate a T3 velocity checkpoint in closed-loop MuJoCo, with no motion library or MM."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motion_matching.play import NEUTRAL, VELOCITY_DEMO, AutoPad, controls, stick
from motion_matching.velocity_policy import CONTROL_DT, VelocityStep, pad_command

STAND = (0.0, 0.0, 0.0)
BASIC = {
    "stand": STAND,
    "forward": (0.8, 0.0, 0.0),
    "reverse": (-0.8, 0.0, 0.0),
    "left": (0.0, 0.55, 0.0),
    "right": (0.0, -0.55, 0.0),
    "turn_left": (0.0, 0.0, 0.55),
    "turn_right": (0.0, 0.0, -0.55),
    "arc_left": (0.8, 0.0, 0.55),
    "arc_right": (0.8, 0.0, -0.55),
}
SWEEP = {
    **BASIC,
    **{f"forward_{x}": (x, 0.0, 0.0) for x in (-1.5, -1.0, -0.4, 0.2, 0.4, 0.6, 1.0, 1.2, 1.5, 1.8, 2.0)},
    **{f"side_{y}": (0.0, y, 0.0) for y in (-1.0, -0.75, -0.3, 0.3, 0.75, 1.0)},
    **{f"turn_{w}": (0.0, 0.0, w) for w in (-0.3, 0.3)},
    **{f"curve_{w}": (0.9, 0.0, w) for w in (-1.5, -1.0, 1.0, 1.5)},
    "diagonal": (0.7, 0.35, 0.0),
    "combined": (0.7, -0.25, -0.45),
}
# Changing commands, including start/stop and sign changes, in one unbroken rollout.
CHANGES = ("stand", "forward", "arc_left", "stand", "left", "right", "reverse", "turn_right", "stand")


def responds(row):
    """Reject standing still or moving the wrong way on any requested axis, even without a fall."""
    target, actual = np.asarray(row["target"]), np.asarray(row["actual"])
    active = target != 0
    return bool(active.any() and (actual[active] / target[active] >= 0.25).all())


def rollout(policy, segments, auto=None, use_pad=False):
    """Steady velocity in the last half of each segment, and falls at any time including the initial stand."""
    policy.reset()
    results = []
    for name, command, seconds in segments:
        target = pad_command(command).tolist() if use_pad else command
        frames = round(seconds / CONTROL_DT)
        samples = []
        for _ in range(frames):
            if auto is not None:
                policy(auto.sample(NEUTRAL, 0, False))
            elif use_pad:
                policy(command)
            else:
                policy.advance(target)
            samples.append(policy.speeds[-1])
            if policy.fallen:
                return {"fell": True, "failed_at": name, "duration": policy.data.time, "segments": results}
        actual = np.mean(samples[frames // 2 :], axis=0)
        yaw_change = float(np.sum(np.asarray(samples)[:, 2]) * CONTROL_DT)
        results.append(
            {
                "name": name,
                "target": list(target),
                "actual": actual.tolist(),
                "error": (actual - target).tolist(),
                "seconds": seconds,
                "yaw_change_rad": yaw_change,
            }
        )
    return {"fell": False, "duration": policy.data.time, "segments": results}


def pad_plan(rng):
    """Unseen analog targets through the same stick dead zone, speed limits and ramps as play."""
    plan = [("stand", NEUTRAL, 1.0)]
    for i in range(10):
        x, y = stick(*rng.uniform(-1.0, 1.0, 2))
        turn = stick(rng.uniform(-1.0, 1.0), 0.0)[0] if i % 3 else 0.0
        trigger = rng.uniform() if i % 2 else float(i % 4 == 0)
        plan.append((f"pad_{i}", (x, y, turn, 0.0, trigger, 0.0, 0), rng.integers(75, 151) * CONTROL_DT))
    return plan + [("stop", NEUTRAL, 3.0)]


def evaluate(
    ckpt,
    sweep=False,
    seconds=5.0,
    random_trials=0,
    seed=42,
    demo_loops=1,
    pad_trials=0,
    heading_hold=False,
    *,
    depth=False,
):
    if depth:
        from motion_matching.depth_policy import DepthStep

        policy = DepthStep(ckpt, heading_hold=heading_hold)
    else:
        policy = VelocityStep(ckpt, heading_hold=heading_hold)
    holds = SWEEP if sweep else BASIC
    tests = {}
    errors = []
    for name, target in holds.items():
        run = rollout(policy, [("warmup", STAND, 1.0), (name, target, seconds)])
        tests[name] = run
        if run["fell"]:
            print(f"{name:16s} fall after {run['duration']:.2f}s ({run['failed_at']})")
            continue
        row = run["segments"][-1]
        errors.append(row["error"])
        print(f"{name:16s} target {np.round(target, 2)}   measured {np.round(row['actual'], 3)}")
    changes = rollout(policy, [(name, BASIC[name], 3.0) for name in CHANGES])
    demo_plan = [(name, pad_command(controls(set(keys))).tolist(), seconds) for seconds, name, keys in VELOCITY_DEMO]
    demo = rollout(policy, demo_plan * demo_loops, AutoPad(None, enabled=True, velocity=True))
    rng = np.random.default_rng(seed)
    random_tests = []
    for _ in range(random_trials):
        plan = [("warmup", STAND, 1.0)]
        for _ in range(10):
            name = str(rng.choice(list(holds)))
            plan.append((name, holds[name], float(rng.integers(50, 151)) * CONTROL_DT))
        random_tests.append(rollout(policy, plan))
    pad_rng = np.random.default_rng([seed, 1])
    analog = [rollout(policy, pad_plan(pad_rng), use_pad=True) for _ in range(pad_trials)]
    pad_errors = [s["error"] for run in analog if not run["fell"] for s in run["segments"][1:-1]]
    moving = [tests[name] for name, cmd in holds.items() if any(cmd)]
    reached = sum(not r["fell"] and responds(r["segments"][-1]) for r in moving)
    demo_moves = [row for row in demo["segments"] if any(row["target"])]
    summary = {
        "heading_hold": heading_hold,
        "holds_survived": len(errors),
        "holds": len(holds),
        "changes_survived": not changes["fell"],
        "moving_responses": reached,
        "moving_holds": len(moving),
        "demo_responsive": not demo["fell"] and all(responds(row) for row in demo_moves),
        "demo_survived": not demo["fell"],
        "demo_seconds": round(demo["duration"], 2),
        "demo_loops": demo_loops,
        "mean_abs_error_survivors": np.abs(errors).mean(0).tolist() if errors else None,
        "pad_survived": sum(not r["fell"] for r in analog),
        "pad_trials": pad_trials,
        "pad_mean_abs_error_survivors": np.abs(pad_errors).mean(0).tolist() if pad_errors else None,
        "random_survived": sum(not r["fell"] for r in random_tests),
        "random_trials": random_trials,
    }
    print(json.dumps(summary))
    return {
        "checkpoint": str(ckpt),
        "dt": CONTROL_DT,
        "axes": ["vx_m_s", "vy_m_s", "wz_rad_s"],
        "summary": summary,
        "holds": tests,
        "changes": changes,
        "demo": demo,
        "random": random_tests,
        "pad": analog,
        "seed": seed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ckpt", type=Path)
    parser.add_argument("--depth", action="store_true", help="Run the same flat tests on a D435 policy")
    parser.add_argument("--sweep", action="store_true", help="Also test low, high and combined commands")
    parser.add_argument("--seconds", type=float, default=5.0, help="Seconds per hold following one second standing")
    parser.add_argument("--random-trials", type=int, default=0)
    parser.add_argument("--pad-trials", type=int, default=0, help="Also run randomized analog stick and trigger trials")
    parser.add_argument("--heading-hold", action="store_true", help="Evaluate with optional play IMU yaw assist")
    parser.add_argument("--demo-loops", type=int, default=1, help="Continuous loops through play.py --velocity --auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if (
        not np.isfinite(args.seconds)
        or args.seconds < 1
        or args.demo_loops < 1
        or min(args.random_trials, args.pad_trials, args.seed) < 0
    ):
        parser.error("Require seconds >= 1, demo-loops >= 1 and nonnegative trial counts and seed")
    report = evaluate(
        args.ckpt,
        args.sweep,
        args.seconds,
        args.random_trials,
        args.seed,
        args.demo_loops,
        args.pad_trials,
        args.heading_hold,
        depth=args.depth,
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
