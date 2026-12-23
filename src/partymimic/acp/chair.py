"""Pinned T3_27 chair references. Free Play only needs the static scene constants."""

import hashlib
import json
from pathlib import Path

import numpy as np

TURN = "sit_walk_turn"
STATIONARY = "sit_chair"
DEFAULT = "quick_turn_v2"
VERSIONS = {TURN: DEFAULT, STATIONARY: "stationary"}
SHA256 = {
    TURN: "d5ef1fae05d4ba3d0f7ea1ab0b8384f721225f73ab784cee20c5a16acb9e6440",
    STATIONARY: "5cb569c3d2b0a0c8626c3e1e39aebfc6a7b33be6d4c0940c5676040a49047dae",
}
ASSETS = Path(__file__).resolve().parents[3] / "assets/motions/t3_27dof/acp_chair"
FRAMES, WALK_START, TURN_START, SIT_START, CONTACT_START = 525, 50, 224, 314, 392
START_XY = (3.6208048, 1.0267582)
# Seat, rear legs, front legs, backrest. Center, half-size, yaw in world metres/radians.
BOXES = (
    (-0.360, 0.004, 0.358, 0.200, 0.250, 0.024, 0.0),
    (-0.538, -0.215, 0.386, 0.016, 0.016, 0.386, 0.0),
    (-0.538, 0.223, 0.386, 0.016, 0.016, 0.386, 0.0),
    (-0.182, -0.215, 0.167, 0.016, 0.016, 0.167, 0.0),
    (-0.182, 0.223, 0.167, 0.016, 0.016, 0.167, 0.0),
    (-0.538, 0.004, 0.702, 0.017, 0.236, 0.085, 0.0),
)


def builtin(name=TURN):
    """Resolve an immutable reference outside any run, cache or training library."""
    root = ASSETS / VERSIONS[name] / "clips"
    boxes = json.loads((root / "terrain.json").read_text())[name]
    digest = hashlib.sha256((root / f"{name}.npz").read_bytes()).hexdigest()
    if digest != SHA256[name] or not np.allclose(boxes, BOXES, atol=1e-8, rtol=0):
        raise ValueError(f"Unexpected T3_27 chair asset or terrain for {name}")
    return root, boxes


def builtin_velocity(name, frames):
    """Use only the SDK's three cmd channels for velocity training and replay."""
    cmd = np.zeros((frames, 3), dtype=np.float32)
    if name == TURN:
        with np.load(ASSETS / DEFAULT / "mm_inputs.npz", allow_pickle=False) as data:
            control = data["control"]
        if frames != FRAMES or control.shape != (291, 7) or not np.isfinite(control).all():
            raise ValueError("Invalid quick-turn SDK control stream")
        # The MM heading channel is not a yaw rate. Rest after the recorded prefix.
        cmd[:len(control)] = control[:, :3]
    return cmd
