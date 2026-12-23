"""T3 push door. The passive joint is simulated, never driven by a motion clip."""

import mujoco as mj
import torch

HINGE = (2.24, 0.5, 0.01)
CLOSED = [
    [2.24, 0.0, 1.01, 0.015, 0.5, 1.0, 0.0],
    [2.175, 0.0, 1.01, 0.022, 0.452, 0.022, 0.0],
]
STIFFNESS, DAMPING, FRICTION, LIMIT = 1.1, 2.4, 0.01, 1.70


def add_to_spec(spec):
    body = spec.worldbody.add_body(name="door", pos=HINGE)
    body.add_joint(
        name="door_hinge",
        type=mj.mjtJoint.mjJNT_HINGE,
        axis=[0, 0, 1],
        limited=True,
        range=[
            0.0,
            LIMIT * (180.0 / 3.141592653589793 if spec.compiler.degree else 1.0),
        ],
        damping=DAMPING,
        stiffness=STIFFNESS,
        frictionloss=FRICTION,
        armature=0.0,
        springref=0.0,
    )
    body.add_geom(
        name="door_panel",
        type=mj.mjtGeom.mjGEOM_BOX,
        pos=[0.0, -0.5, 1.0],
        size=[0.015, 0.50, 1.0],
        mass=6.0,
        rgba=[1.0, 0.63, 0.025, 1.0],
        priority=2,
        friction=[0.2, 0.005, 0.0001],
        contype=1,
        conaffinity=0,
    )
    body.add_geom(
        name="door_bar",
        type=mj.mjtGeom.mjGEOM_CAPSULE,
        fromto=[-0.065, -0.93, 1.0, -0.065, -0.07, 1.0],
        size=[0.022, 0.0, 0.0],
        mass=0.4,
        rgba=[0.12, 0.15, 0.18, 1.0],
        priority=2,
        friction=[0.3, 0.005, 0.0001],
        contype=1,
        conaffinity=0,
    )


def boxes(angle):
    """Panel and bar OBBs for the depth and probe queries. Physics uses a capsule for the bar."""
    c, s = angle.cos(), angle.sin()
    x, y = HINGE[0] + 0.5 * s, HINGE[1] - 0.5 * c

    def geom(x, y, hx, hy, hz):
        one = torch.ones_like(x)
        return torch.stack((x, y, one * 1.01, one * hx, one * hy, one * hz, angle), -1)

    return torch.stack(
        (
            geom(x, y, 0.015, 0.5, 1.0),
            geom(x - 0.065 * c, y - 0.065 * s, 0.022, 0.452, 0.022),
        ),
        -2,
    )


def load_reference(motion, directory):
    import numpy as np
    from pathlib import Path

    rows = []
    for name, n, active in zip(
        motion.names,
        motion.clip_len.tolist(),
        motion.clip_has_terrain.tolist(),
        strict=True,
    ):
        if not active:
            rows.append(np.zeros((n, 2), "f"))
            continue
        with np.load(Path(directory) / (name + ".npz"), allow_pickle=False) as data:
            h = data["door_state"]
            if (
                h.shape != (n, 2)
                or not np.isfinite(h).all()
                or not 1.4 < h[:, 0].max() < LIMIT + 0.01
            ):
                raise ValueError(f"Invalid hinge trajectory {name}")
            rows.append(h)
    motion.hinge = torch.tensor(
        np.concatenate(rows), device=motion.device, dtype=torch.float32
    )


# The first two boxes are the panel and bar. The unused last slot's x coordinate
# stores opening speed, a scalar unchanged by mirroring the complete scene.
def context(xi, angle, rate):
    from .terrain import XI_DIM

    active = xi[..., -XI_DIM + 2] > 0
    geom = boxes(angle).flatten(-2)
    scene = torch.where(active[..., None], geom, xi[..., -XI_DIM : -XI_DIM + 14])
    return torch.cat(
        (
            xi[..., :-XI_DIM],
            scene,
            xi[..., -XI_DIM + 14 : -7],
            rate[..., None],
            xi[..., -6:],
        ),
        -1,
    )


def predict(xi, impulse):
    """One 20 ms imagination step. Learn contact impulse over passive hinge motion."""
    from .terrain import XI_DIM

    active = xi[..., -XI_DIM + 2] > 0
    a, v = xi[..., -XI_DIM + 6].abs(), xi[..., -7]
    # Inertia about the pivot from the panel and bar geoms in the compiled model.
    free = (
        v - 0.02 * (STIFFNESS * a + FRICTION * torch.tanh(100 * v)) / 2.128562605
    ) / (1 + 0.02 * DAMPING / 2.128562605)
    speed = torch.where(
        active, (free + 0.2 * impulse).clamp(-6, 6), torch.zeros_like(v)
    )
    angle = a + 0.01 * (v + speed)
    speed = torch.where((angle < 0) | (angle > LIMIT), torch.zeros_like(speed), speed)
    return angle.clamp(0, LIMIT), speed


class PassiveDoor:
    def __init__(self, env):
        import numpy as np

        self.env = env
        sim = env.sim
        model = sim.mj_model
        joint = model.joint("door_hinge")
        self.q, self.v = int(joint.qposadr[0]), int(joint.dofadr[0])
        self.body = model.body("door").id
        np.testing.assert_allclose(joint.range, [0, LIMIT])
        np.testing.assert_allclose(
            [
                model.body_mass[self.body],
                model.dof_M0[self.v],
                model.jnt_stiffness[joint.id],
                model.dof_damping[self.v],
                model.dof_frictionloss[self.v],
            ],
            [6.4, 2.128562605, STIFFNESS, DAMPING, FRICTION],
            rtol=1e-6,
        )
        sim.expand_model_fields(("body_pos",))
        print(
            "Passive door: 6.4 kg, hinge 0..1.70 rad, k=1.1, damping=2.4, friction=0.01",
            flush=True,
        )

    def reset(self, frames, ids=None, mask=None):
        e = self.env
        sim, m = e.sim, e.motion
        i = slice(None) if ids is None else ids
        active = m.clip_has_terrain[m.clip_id[frames]]
        a, v = m.hinge[frames].unbind(-1)
        # Flat worlds keep a distant, separate hinge. There is no solid mocap proxy.
        for target, value in (
            (sim.model.body_pos[:, self.body, 0], torch.where(active, HINGE[0], 500.0)),
            (sim.data.qpos[:, self.q], a),
            (sim.data.qvel[:, self.v], v),
        ):
            target[i] = value if mask is None else torch.where(mask, value, target)
        self.sync()

    def sync(self):
        e = self.env
        d = e.sim.data
        e.xi.copy_(context(e.xi, d.qpos[:, self.q], d.qvel[:, self.v]))
