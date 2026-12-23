"""Compare Play controls on flat ground, including the joystick ramp and neutral stop."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import glfw as gl
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motion_matching.depth_policy import DepthStep, depth_pad
from motion_matching.play import NEUTRAL, controls
from motion_matching.velocity_policy import VelocityStep, pad_command

CASES = {
    "W": controls({gl.KEY_W}),
    "stand": NEUTRAL,
    "1.2": depth_pad(100, 1.2),
    "0.4": depth_pad(100, 0.4),
    "S": controls({gl.KEY_S}),
    "A": controls({gl.KEY_A}),
    "D": controls({gl.KEY_D}),
    "Q": controls({gl.KEY_Q}),
    "E": controls({gl.KEY_E}),
    "1.6": depth_pad(100, 1.6),
    "0.6": depth_pad(100, 0.6),
}


def measure(step, pad):
    """Stand for 1 s, hold a stick position for 8 s, then release for 2 s."""
    step.reset()
    positions, speeds = [], []
    for i in range(550):
        q, _ = step(pad if 50 <= i < 450 else NEUTRAL)
        positions.append(q[:3])
        speeds.append(step.speeds[-1])
        if step.fallen:
            break
    p, v = np.array(positions), np.array(speeds)
    completed = not step.fallen and len(v) == 550
    return {
        "fell": bool(step.fallen),
        "time_s": 0.02 * len(p),
        "target": pad_command(pad).tolist(),
        "steady": v[250:450].mean(0).tolist() if completed else None,
        "yaw_deg": float(np.rad2deg(v[:450, 2].sum() * 0.02)),
        "position_at_release_m": p[:450][-1].tolist(),
        "z_swing_cm": float(100 * np.ptp(p[250:450, 2])) if completed else None,
        "last_second_drift_m": float(np.linalg.norm(p[-1, :2] - p[499, :2]))
        if completed
        else None,
    }


def evaluate(checkpoint, cases, output):
    meta = torch.load(checkpoint, weights_only=True, map_location="cpu")
    cls = DepthStep if meta["args"].get("depth") else VelocityStep
    step = cls(checkpoint)
    results = {}
    for name in cases:
        r = results[name] = measure(step, CASES[name])
        v = "fall" if r["fell"] else np.round(r["steady"], 3)
        print(f"{name:5}  actual {v}   yaw {r['yaw_deg']:+.1f} deg", flush=True)
    summary = {
        "checkpoint": str(checkpoint),
        "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "iteration": int(meta["iteration"]),
        "depth_resolution": step.actor.vision.resolution if cls is DepthStep else None,
        "heading_hold": False,
        "trials": results,
    }
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    p.add_argument("--output", type=Path)
    evaluate(**vars(p.parse_args()))
