"""Shared 50 Hz joystick sampling for online play and offline flat-ground datasets."""
from pathlib import Path

import numpy as np

SDK = Path(__file__).resolve().parent / "lib/mm_core"
FPS = 50


def validate(cfg):
    if any(type(cfg[k]) is not int or cfg[k] < 1 for k in ("workers", "clips")):
        raise ValueError("workers and clips must be positive integers")
    if type(cfg["seed"]) is not int or cfg["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not 0 <= cfg["face_and_go_probability"] <= 1:
        raise ValueError("Invalid mode probability")
    if not cfg["target_degrees"] or not all(0 < d <= 179 for d in cfg["target_degrees"]):
        raise ValueError("Target angles must be in (0, 179] degrees")
    valid = {"forward", "reverse", "strafe", "arc_left", "arc_right", "s_curve", "pivot",
             "target_turn", "stop_go", "change_speed", "idle"}
    if not set(cfg["events"]) <= valid:
        raise ValueError("Unknown event")
    for weights in [cfg["events"].values(), [p["weight"] for p in cfg["speed_profiles"].values()]]:
        if not all(np.isfinite(w) and w >= 0 for w in weights) or sum(weights) <= 0:
            raise ValueError("Weights must be nonnegative with a positive sum")
    if not cfg["turn_stick"]:
        raise ValueError("Missing turn ranges")
    ranges = [cfg[k] for k in ("strafe_stick", "strafe_l2", "strafe_start_fraction", "stick_noise_std")]
    ranges.extend(cfg["turn_stick"].values())
    ranges.extend(p[k] for p in cfg["speed_profiles"].values() for k in ("stick", "l2"))
    if not all(0 <= a <= b <= 1 for a, b in ranges):
        raise ValueError("Invalid normalized range")
    for k, v in cfg.items():
        if k.endswith("_s") and not (0 < v[0] <= v[1] and np.isfinite(v[1])):
            raise ValueError(f"Invalid time interval: {k}")
    if cfg["hold_s"][0] < 3/FPS or cfg["seconds"] < 2*cfg["strafe_s"][0]:
        raise ValueError("Too little time for the configured events")
    if cfg["package"] not in [p.name for p in (SDK/"runtime_packages").glob("mmrp-*")]:
        raise ValueError("Unknown runtime package")


def session(cfg, index):
    rng = np.random.default_rng([cfg["seed"], index])
    n = round(cfg["seconds"] * FPS)
    pad = np.zeros((n, 7))
    events = []
    noise = rng.uniform(*cfg["stick_noise_std"])

    def ticks(key):
        return max(1, round(FPS * rng.uniform(*cfg[key])))

    def pick(weights):
        w = np.array(list(weights.values()), dtype=float)
        return rng.choice(list(weights), p=w/w.sum())

    def push(length, kind, x=0., y=0., rx=0., ry=0., trigger=0., button=0, snap=False):
        nonlocal t
        end = min(n, t + length)
        if end <= t:
            return
        axes = np.array([x, y, rx, ry, trigger])
        m = end - t
        # Small correlated thumb corrections, keeping released axes at rest.
        knots = np.arange(0, m + 1, ticks("correction_s"))
        values = np.tile(axes, (m, 1))
        for j in np.flatnonzero(axes):
            values[:, j] += np.interp(np.arange(m), knots, rng.normal(0, noise, len(knots)))
        phase = np.minimum(1, np.arange(1, m+1) / ticks("snap_s" if snap else "ramp_s"))
        alpha = (phase**2 * (3 - 2*phase))[:, None]
        values = pad[t-1, :5] * (1-alpha) + values * alpha
        for j in (0, 2):
            v = values[:, j:j+2]
            v /= np.maximum(1, np.linalg.norm(v, axis=1, keepdims=True))
        values[:, 4] = values[:, 4].clip(0, 1)
        pad[t:end, :5] = values
        pad[t:end, 6] = button
        events.append([t, end, kind])
        t = end

    profiles = cfg["speed_profiles"]
    weights = {k: v["weight"] for k, v in profiles.items()}
    face = rng.random() < cfg["face_and_go_probability"]
    t = 0
    push(6, "neutral")
    # Schedule both lateral directions in yaw-rate mode, even for Face & Go sessions.
    start_side = round(n*rng.uniform(*cfg["strafe_start_fraction"]))
    sides = list(rng.permutation([-1, 1]))
    next_side = start_side
    while t < n:
        if sides and t >= next_side:
            side = sides.pop()
            push(ticks("strafe_s"), "side_right" if side > 0 else "side_left",
                 x=side*rng.uniform(*cfg["strafe_stick"]), trigger=rng.uniform(*cfg["strafe_l2"]))
            next_side = t + ticks("hold_s")
            if not sides and face:
                push(15, "neutral", snap=True)
                push(6, "Y", button=8)
                push(6, "neutral")
            continue
        kind = pick(cfg["events"])
        p = profiles[pick(weights)]
        speed = rng.uniform(*p["stick"])
        trigger = rng.uniform(*p["l2"])
        duration = ticks("hold_s")
        sign = rng.choice([-1, 1])
        turn = rng.uniform(*cfg["turn_stick"][rng.choice(list(cfg["turn_stick"]))])
        if kind == "idle":
            push(ticks("idle_s"), kind)
        elif kind == "pivot":
            push(ticks("turn_s"), kind, rx=sign*turn)
        elif kind == "target_turn":
            angle = np.deg2rad(sign*rng.choice(cfg["target_degrees"]))
            push(20, "release", snap=True)
            push(ticks("target_hold_s"), kind, rx=np.sin(angle), ry=np.cos(angle), button=1024, snap=True)
            push(round(FPS*(1.2 + abs(angle)/1.3)), "settle", snap=True)
        elif kind == "stop_go":
            push(duration//2, "approach", y=speed, trigger=trigger)
            push(ticks("abrupt_stop_s"), "stop", snap=True)
            push(duration//2, "restart", y=rng.uniform(0.8, 1), trigger=trigger, snap=True)
        elif kind == "change_speed":
            for _ in range(3):
                push(duration//3, kind, y=rng.uniform(0.5, 1), trigger=rng.random())
        elif kind == "s_curve":
            for direction in (sign, -sign):
                push(duration//2, kind, y=speed, rx=direction*turn, trigger=trigger)
        elif kind == "strafe":
            push(duration, kind, x=sign*speed, trigger=trigger)
        elif kind in ("forward", "reverse", "arc_left", "arc_right"):
            rx = {"arc_left": -turn, "arc_right": turn}.get(kind, 0.)
            push(duration, kind, y=-speed if kind == "reverse" else speed, rx=rx, trigger=trigger)
        else:
            raise ValueError(kind)
    if sides:
        raise ValueError("Insufficient time for both lateral segments")
    return pad, events
