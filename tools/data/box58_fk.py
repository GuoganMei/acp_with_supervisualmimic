"""Geometric checks on T3 collision capsules, using MuJoCo signed distances."""

from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

MODEL = Path(__file__).resolve().parents[2] / "assets/t3_27dof/t3_27.xml"


class Geometry:
    def __init__(self):
        spec = mj.MjSpec.from_file(str(MODEL))
        spec.worldbody.add_geom(
            name="target",
            type=mj.mjtGeom.mjGEOM_BOX,
            size=[0.8, 0.4575, 0.29],
            contype=0,
            conaffinity=0,
        )
        self.m = m = spec.compile()
        self.d = mj.MjData(m)
        self.box = m.geom("target").id
        m.geom_sameframe[self.box] = 0
        self.ids = np.array(
            [i for i in range(m.ngeom) if m.geom(i).name.endswith("_collision")]
        )
        assert (m.geom_type[self.ids] == mj.mjtGeom.mjGEOM_CAPSULE).all()
        self.feet = [m.body(s + "_ankle_roll_link").id for s in ("left", "right")]
        self.foot = np.array(["_foot" in m.geom(i).name for i in self.ids])
        self.hand = np.array(["wrist_roll" in m.geom(i).name for i in self.ids])

    def place(self, b):
        assert np.allclose(b[3:6], [0.8, 0.4575, 0.29])
        self.m.geom_pos[self.box] = b[:3]
        self.m.geom_quat[self.box] = [np.cos(b[6] / 2), 0, 0, np.sin(b[6] / 2)]

    def update(self, q):
        self.d.qpos[:] = q
        mj.mj_fwdPosition(self.m, self.d)

    def gap(self, geom):
        return mj.mj_geomDistance(self.m, self.d, geom, self.box, 0.15, None)

    def correct(self, q, b):
        """Move the swinging shin clear of the lip. Penalize ankle displacement."""
        self.place(b)
        q = q.copy()
        for side, name in enumerate(("left", "right")):
            knee = self.m.geom(name + "_knee_link_collision").id
            ankle = self.feet[side]
            j = slice(7 + 6 * side, 13 + 6 * side)
            delta = np.zeros_like(q[:, j])
            for i, x in enumerate(q):
                self.update(x)
                if self.gap(knee) > 0.01:
                    continue
                foot = self.d.xpos[ankle].copy()
                rot = self.d.xmat[ankle].copy()

                def residual(
                    offset, x=x, j=j, knee=knee, ankle=ankle, foot=foot, rot=rot
                ):
                    y = x.copy()
                    y[j] += offset
                    self.update(y)
                    return np.r_[
                        10 * min(0, self.gap(knee) - 0.004),
                        self.d.xpos[ankle] - foot,
                        0.035 * (self.d.xmat[ankle] - rot),
                        0.025 * offset,
                    ]

                bounds = self.m.jnt_range[1 + 6 * side : 7 + 6 * side].T - x[j]
                delta[i] = least_squares(
                    residual,
                    np.zeros(6),
                    bounds=(
                        np.minimum(bounds[0], -0.0001),
                        np.maximum(bounds[1], 0.0001),
                    ),
                    max_nfev=35,
                ).x
            q[:, j] += gaussian_filter1d(delta, 0.85, axis=0)
        return q

    def distances(self, q, b):
        self.place(b)
        gap = np.empty((len(q), len(self.ids)))
        floor = np.empty_like(gap)
        size = self.m.geom_size[self.ids]
        for i, x in enumerate(q):
            self.update(x)
            floor[i] = (
                self.d.geom_xpos[self.ids, 2]
                - size[:, 0]
                - size[:, 1] * abs(self.d.geom_xmat[self.ids, 8])
            )
            gap[i] = [self.gap(int(g)) for g in self.ids]
        return floor, gap
