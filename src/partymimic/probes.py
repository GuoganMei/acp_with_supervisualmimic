"""T3 collision capsules for privileged features and depth self-occlusion."""

import mujoco as mj
import numpy as np
import torch

from .kinematics import Kinematics
from .rotations import axis_angle_to_mat, mv3


@torch.no_grad()
def closest_box(points, boxes):
    """Select a box per probe. Re-evaluate its distance with gradients in surface()."""
    # Compare signed distances in each oriented box frame. Parking slots are excluded.
    x, y, z = (points.unsqueeze(-2) - boxes[..., None, :, :3]).unbind(-1)
    c = boxes[..., None, :, 6].cos()
    s = boxes[..., None, :, 6].sin()
    a = (x * c + y * s).abs() - boxes[..., None, :, 3]
    b = (y * c - x * s).abs() - boxes[..., None, :, 4]
    d = z.abs() - boxes[..., None, :, 5]
    outer = (a.relu().square() + b.relu().square() + d.relu().square()).sqrt()
    inner = torch.maximum(torch.maximum(a, b), d).clamp_max(0)
    dist = torch.where(boxes[..., None, :, 2] < -9, torch.inf, outer + inner)
    nearest = dist.argmin(-1, keepdim=True)
    return boxes.gather(-2, nearest.expand(*nearest.shape[:-1], 7))


def surface(points, box):
    """Closest of the ground and one upright yawed box per row. PARK lies below ground."""
    if box.ndim < points.ndim:
        box = box.unsqueeze(-2)
    c, s = box[..., 6].cos(), box[..., 6].sin()
    x, y, z = (points - box[..., :3]).unbind(-1)
    local = torch.stack((c * x + s * y, c * y - s * x, z), -1)
    gap = local.abs() - box[..., 3:6]
    positive = gap.relu()
    length = positive.norm(dim=-1, keepdim=True)
    face, idx = gap.max(-1, keepdim=True)
    dist = (length + face.clamp_max(0)).squeeze(-1)
    axis = torch.zeros_like(local).scatter(-1, idx, 1.0)
    n = torch.where(length > 0, positive / length.clamp_min(1e-8), axis)
    nx, ny, nz = torch.where(local < 0, -n, n).unbind(-1)
    ground = points[..., 2]
    use = ground < dist
    zero = torch.zeros_like(ground)
    normal = torch.stack(
        (
            torch.where(use, zero, c * nx - s * ny),
            torch.where(use, zero, s * nx + c * ny),
            torch.where(use, 1.0, nz),
        ),
        -1,
    )
    return torch.where(use, ground, dist), normal


class TerrainProbe:
    """Upright obstacles and floor. All positions are differentiable in the imagined state."""

    def __init__(self, robot, device, reach=0.25, box_count=1):
        self.box_count = box_count
        fk = Kinematics(robot, device)
        m = mj.MjModel.from_xml_path(robot.mjcf_path)
        self.reach = reach
        # Lift each link to successive 2**k ancestors in parallel. Root maps to identity.
        parent = np.maximum(fk.parent, 0)
        self.parents = []
        while np.any(parent):
            self.parents.append(torch.as_tensor(parent, device=device))
            parent = parent[parent]
        self.joints = torch.tensor(np.maximum(fk.joint_idx, 0), device=device)
        self.mask = torch.tensor(np.array(fk.joint_idx) >= 0, device=device)
        self.offset, self.base, self.axes = fk.off_p.clone(), fk.off_R.clone(), fk.axes
        self.offset[0] = 0
        self.base[0] = torch.eye(3, device=device)
        rows, local, radii, capsules = [], [], [], []
        for i in range(m.ngeom):
            if not m.geom(i).name.endswith("_collision"):
                continue
            assert m.geom_type[i] == mj.mjtGeom.mjGEOM_CAPSULE
            body = fk.body_names.index(m.body(m.geom_bodyid[i]).name)
            mat = np.zeros(9)
            mj.mju_quat2Mat(mat, m.geom_quat[i])
            offset = mat[2::3] * m.geom_size[i, 1]
            ends = m.geom_pos[i] + np.stack([offset, -offset])
            radius = m.geom_size[i, 0]
            if body:
                capsules.append((body, ends, radius))
            for pt in ends:
                for j, r in enumerate(rows):
                    if r == body and np.linalg.norm(pt - local[j]) < 0.03:
                        radii[j] = max(radii[j], radius)
                        break
                else:
                    rows.append(body)
                    local.append(pt)
                    radii.append(radius)

        def tensor(a):
            return torch.tensor(np.array(a), dtype=torch.float32, device=device)

        self.rows = torch.tensor(rows, device=device)
        self.local, self.radius = tensor(local), tensor(radii)
        ids, ends, rad = zip(*capsules)
        self.links = torch.tensor(ids, device=device)
        self.ends, self.rad = tensor(ends), tensor(rad)
        self.dim = 4 * len(rows)

    def fk(self, q):
        r = self.base @ axis_angle_to_mat(self.axes, q[..., self.joints] * self.mask)
        p = self.offset.expand_as(r[..., 0])
        for parent in self.parents:
            upper = r[..., parent, :, :]
            p = p[..., parent, :] + mv3(upper, p)
            r = upper @ r
        return p, r

    def capsules(self, q):
        p, r = self.fk(q)
        return p[:, self.links, None, :] + self.ends @ r[:, self.links].transpose(
            -1, -2
        )

    def points(self, p, r, q):
        pos, rot = self.fk(q)
        body = pos[..., self.rows, :] + mv3(rot[..., self.rows, :, :], self.local)
        return p[..., None, :] + body @ r.transpose(-1, -2)

    def __call__(self, state, boxes):
        p, r, q = state[0], state[1], state[4]
        points = self.points(p, r, q)
        box = boxes[..., :7]
        if self.box_count > 1:
            box = closest_box(
                points, boxes.unflatten(-1, (-1, 7))[..., : self.box_count, :]
            )
        dist, n = surface(points, box)
        clearance = ((dist - self.radius) / self.reach).clamp(-1.0, 1.0)
        normal = (n @ r) * (1 - clearance).clamp_max(1.0)[..., None]
        return torch.cat([clearance, normal.flatten(-2)], -1)
