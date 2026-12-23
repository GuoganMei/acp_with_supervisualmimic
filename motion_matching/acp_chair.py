"""T3 chair playback and the historical velocity-only splice."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from partymimic.acp import chair
from partymimic.acp.chair import builtin_velocity as builtin_velocity

WALK = "mm__velocity_00230__d4323cb608e06dd1"
TURN = chair.TURN


def yaw(q):
    w, x, y, z = q
    return np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def make_turn(root, boxes):
    # The last second of this segment is a recorded stop. Align its standing
    # heading and horizontal position to the beginning of the chair clip.
    with np.load(root/(WALK+".npz")) as walk, np.load(root/"sit_chair.npz") as sit:
        assert np.array_equal(walk["joint_names"], sit["joint_names"])
        assert walk["fps"].item() == sit["fps"].item() == 50
        keys = ("body_pos_w", "body_quat_w", "joint_pos", "velocity_command")
        before = {k: walk[k][513:784].copy() for k in keys}
        assert not before["velocity_command"][-50:].any()
        p = before["body_pos_w"][:, 0, :2]
        q = before["body_quat_w"][:, 0]
        angle = yaw(sit["body_quat_w"][0, 0])-yaw(q[-1])
        c, s = np.cos(angle), np.sin(angle)
        p[:] = (p-p[-1]) @ np.array([[c, s], [-s, c]]) + sit["body_pos_w"][0, 0, :2]
        c, s = np.cos(angle/2), np.sin(angle/2)
        w, x, y, z = q.T.copy()
        q[:] = np.stack((c*w-s*z, c*x-s*y, c*y+s*x, c*z+s*w), axis=-1)
        if q[-1] @ sit["body_quat_w"][0, 0] < 0:
            q *= -1
        # Blend only the stationary tail, then keep the final pose for two seconds.
        t = np.linspace(0, 1, 21, dtype=np.float32)
        blend = t*t*(3-2*t)
        result = {}
        for k, a in before.items():
            b = sit[k]
            if k != "velocity_command":
                a[-21:] += (b[0]-a[-21:])*blend.reshape((-1,)+(1,)*(a.ndim-1))
            if k == "body_quat_w":
                a /= np.linalg.norm(a, axis=-1, keepdims=True)
            result[k] = np.concatenate((a[:-1], b, b[-1:].repeat(100, axis=0)))
        temp = TemporaryDirectory(prefix="acp_chair_")
        folder = Path(temp.name)
        np.savez(folder/(TURN+".npz"), **result, fps=sit["fps"], joint_names=sit["joint_names"])
        (folder/"terrain.json").write_text(json.dumps({TURN: boxes}))
    return temp
