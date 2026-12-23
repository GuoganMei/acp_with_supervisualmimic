"""One command contract for physical steps, imagination and Play."""
import hashlib
from pathlib import Path

import numpy as np
import torch

from ..rotations import yaw_mat


def width(mode):
    if mode not in ("velocity", "goal_xy"):
        raise ValueError(f"Unknown ACP command mode {mode!r}")
    return 2 if mode == "goal_xy" else 3


def encode_xy(state, target, radius):
    p, rot = state[:2]
    delta = target - p[:, :2]
    local = (delta[:, None] @ yaw_mat(rot)[:, :2, :2]).squeeze(1)
    return local / local.norm(dim=-1, keepdim=True).clamp_min(radius)


def reference_command(motion, state, frame):
    if hasattr(motion, "goal_xy_w"):
        return encode_xy(state, motion.goal_xy_w[frame], .3)
    return motion.velocity_command[frame]


def flat_labels(clip, frames, name):
    if "goal_xy" not in clip or "goal_valid" not in clip:
        raise ValueError(f"{name}: missing goal_xy or goal_valid (world XY in metres). Velocity labels cannot substitute.")
    xy = clip["goal_xy"]
    if xy.shape != (frames, 2) or xy.dtype.kind != "f" or not np.isfinite(xy).all():
        raise ValueError(f"{name}: expected finite floating point goal_xy[{frames},2]")
    valid = clip["goal_valid"]
    if valid.shape != (frames,) or valid.dtype != np.bool_:
        raise ValueError(f"{name}: expected boolean goal_valid[{frames}]")
    # The SDK writes a zero placeholder when idle. Hold the reference position.
    return np.where(valid[:, None], xy, clip["body_pos_w"][:, 0, :2]).astype(np.float32)


def future_frames(name, frames, seed):
    # One reproducible uniform draw per frame. Subset Play and replay get the
    # same world target regardless of the order in which clips are loaded.
    key = hashlib.sha256(f"{seed}/{name}".encode()).digest()[:8]
    rng = np.random.default_rng(int.from_bytes(key, "little"))
    return np.minimum(np.arange(frames) + rng.integers(25, 76, frames), frames - 1)


def load_xy(motion, directory, seed, *, terrain_goal="lookahead", keep_valid=False):
    """Build world targets once, indexed by the exact same frame as the pose."""
    if terrain_goal not in ("lookahead", "final"):
        raise ValueError(f"Invalid ACP terrain goal {terrain_goal!r}")
    if hasattr(motion, "velocity_command"):
        raise ValueError("Cannot mix ACP velocity and XY commands")
    if motion.clip_has_terrain is None:
        raise ValueError("Load terrain before computing XY targets")
    targets = np.empty((motion.num_frames, 2), dtype=np.float32)
    valid = np.ones(motion.num_frames, dtype=bool) if keep_valid else None
    root = motion.root_p[:, :2].detach().cpu().numpy()
    for name, start, length, terrain in zip(motion.names, motion.clip_start.tolist(), motion.clip_len.tolist(),
                                             motion.clip_has_terrain.tolist(), strict=True):
        segment = slice(start, start + length)
        if terrain and terrain_goal == "final":
            # Broadcast only within this clip. Even late curriculum resets
            # and imagined steps point to the same world-space endpoint.
            targets[segment] = root[start + length - 1]
        elif terrain:
            targets[segment] = root[segment][future_frames(name, length, seed)]
        else:
            with np.load(Path(directory)/(name+".npz"), allow_pickle=False) as clip:
                if clip["fps"].item() != 50 or clip["joint_names"].tolist() != list(motion.kin.joint_names):
                    raise ValueError(f"{name}: expected 50 Hz and T3 joint order")
                targets[segment] = flat_labels(clip, length, name)
                if keep_valid:
                    valid[segment] = clip["goal_valid"]
    if keep_valid:
        motion.h_valid = torch.from_numpy(valid).to(motion.root_p.device)
    if not np.isfinite(targets).all():
        raise ValueError("Nonfinite ACP targets")
    motion.goal_xy_w = torch.from_numpy(targets).to(motion.root_p.device)
