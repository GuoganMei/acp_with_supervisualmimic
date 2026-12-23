"""T3 contact sites, shared across offline labels, imagination and play."""
import mujoco as mj
import numpy as np
import torch

from ..probes import closest_box, surface


def scene_surface(points, boxes):
    """Select one nearest tread for each sample, then compare with the floor."""
    if boxes.ndim == 2:
        boxes = boxes[:, None, :]
    flat = points.reshape(points.shape[0], -1, 3)
    near = closest_box(flat, boxes) if boxes.shape[1] > 1 else boxes
    distance, normal = surface(flat, near)
    return distance.reshape(points.shape[:-1]), normal.reshape_as(points)

BODIES = tuple(side + "_" + joint + "_link"
               for joint in ("ankle_roll", "knee", "wrist_roll", "elbow")
               for side in ("left", "right")) + ("pelvis",)


def geom_groups(m):
    """-2 is environment, -1 is other robot geometry. Never count self contact."""
    ids = np.full(m.ngeom, -1, dtype=np.int32)
    for i in range(m.ngeom):
        body = m.geom_bodyid[i]
        name = m.body(body).name.split("/")[-1]
        if body == 0 or m.body_mocapid[body] >= 0 or m.geom_type[i] == mj.mjtGeom.mjGEOM_PLANE:
            ids[i] = -2
        elif name in BODIES and m.geom(i).name.endswith("_collision"):
            ids[i] = BODIES.index(name)
    if set(range(9)) - set(ids):
        raise ValueError("Missing T3 contact geometry")
    return ids


class Sites:
    def __init__(self, robot, kin, device):
        self.kin = kin
        self.ids = [robot.tracked_bodies.index(b) for b in BODIES]
        m = mj.MjModel.from_xml_path(robot.mjcf_path)
        groups = geom_groups(m)
        points, radii = [], []
        for k in range(9):
            geoms = np.where(groups == k)[0]
            # Three longitudinal sole strips spanning the heel, midfoot and toe.
            if k < 2:
                geoms = [i for i in geoms if any(f"foot{j}_" in m.geom(i).name for j in (2, 4, 6))]
            assert len(geoms) == (3 if k < 2 else 1)
            xyz, rad = [], []
            for i in geoms:
                assert m.geom_type[i] == mj.mjtGeom.mjGEOM_CAPSULE
                mat = np.zeros(9)
                mj.mju_quat2Mat(mat, m.geom_quat[i])
                r, h = m.geom_size[i, :2]
                u = np.linspace(-h, h, 9 // len(geoms))
                xyz.extend(m.geom_pos[i] + u[:, None] * mat[2::3])
                rad.extend([r] * len(u))
            points.append(xyz)
            radii.append(rad)
        self.xyz, self.r = [torch.tensor(np.array(x), dtype=torch.float32, device=device) for x in (points, radii)]

    def __call__(self, state, box):
        p, rot, v, w = self.kin.forward(*state)
        p, rot, v, w = p[:, self.ids], rot[:, self.ids], v[:, self.ids], w[:, self.ids]
        centers = p[:, :, None] + self.xyz @ rot.transpose(-1, -2)
        distance, n = scene_surface(centers, box)
        gap = distance - self.r
        # Soft closest point on each link. Keep the deepest sample for penetration.
        weights = (-gap / .006).softmax(-1)
        def avg(x):
            return (weights[..., None] * x).sum(-2)
        body = avg(centers - self.r[..., None] * n)
        vel = v + torch.cross(w, body - p, dim=-1)
        return (weights * gap).sum(-1), gap.amin(-1), body, avg(n), vel
