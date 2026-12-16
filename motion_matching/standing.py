"""Collect full-length, settled MM idle windows after varied discarded approaches."""
import numpy as np


def metrics(pos, quat, joints, fps):
    w, x, y, z = quat.T
    yaw = np.unwrap(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
    velocity = np.diff(pos[:, :2], axis=0)*fps
    legs = np.diff(joints[:, :12], axis=0)*fps
    return dict(speed=float(np.linalg.norm(velocity, axis=1).max()),
                yaw_rate=float(np.abs(np.diff(yaw)).max()*fps),
                leg_rms=float(np.sqrt(np.mean(legs**2, axis=1)).max()),
                xy_span=float(np.linalg.norm(np.ptp(pos[:, :2], axis=0))),
                yaw_span=float(np.ptp(yaw)))


def collect(cfg, i, fps, rollout):
    settings = cfg["standing"]
    rng = np.random.default_rng([cfg["seed"], i])
    n = round(cfg["seconds"]*fps)
    approaches = settings["approaches"]
    for attempt in range(settings["max_attempts"]):
        kind = list(approaches)[(i+attempt) % len(approaches)]
        move = round(rng.uniform(*settings["move_seconds"])*fps)
        settle = round(rng.uniform(*settings["settle_seconds"])*fps)
        start = 6+move+settle
        pad = np.zeros((start+n, 7))
        pad[6:6+move, :3] = np.array(approaches[kind])*rng.uniform(*settings["stick"])
        raw = rollout(pad)[start:]
        stats = metrics(raw[:, :3], raw[:, 3:7], raw[:, 7:34], fps)
        if all(stats[k] <= limit for k, limit in settings["limits"].items()):
            return pad, raw, dict(approach=kind, attempt=attempt, discarded=start, metrics=stats)
    raise ValueError(f"No stable standing take for clip {i}: {stats}")
