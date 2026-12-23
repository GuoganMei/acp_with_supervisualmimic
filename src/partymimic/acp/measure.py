"""Per-link environment forces and measured centres of pressure for post-training."""
import torch
import warp as wp
from mujoco_warp._src.support import contact_force_fn, vec5

from .geometry import geom_groups


@wp.kernel
def _contacts(cone: int, frame: wp.array[wp.mat33], friction: wp.array[vec5],
              dim: wp.array[int], address: wp.array2d[int], world: wp.array[int],
              force: wp.array2d[float], njmax: int, count: wp.array[int],
              geom: wp.array[wp.vec2i], groups: wp.array[int], pos: wp.array[wp.vec3],
              out: wp.array3d[float]):
    i = wp.tid()
    if i >= count[0]:
        return
    a = groups[geom[i][0]]
    b = groups[geom[i][1]]
    j = wp.max(a, b)
    if wp.min(a, b) != -2 or j < 0:
        return
    w = world[i]
    f = contact_force_fn(cone, frame, friction, dim, address, force, njmax, count, w, i, True)
    sign = wp.where(a == -2, 1., -1.)
    for k in range(3):
        wp.atomic_add(out, w, j, k, sign * f[k])
        wp.atomic_add(out, w, j, 3 + k, wp.abs(f[2]) * pos[i][k])
    wp.atomic_add(out, w, j, 6, wp.abs(f[2]))


class MeasuredContacts:
    """Take the net vertical force peak over four solver steps, and the CoP at that peak."""
    def __init__(self, sim, n, device, motor=None):
        self.sim = sim
        self.groups = wp.array(geom_groups(sim.mj_model), dtype=wp.int32, device=device)
        self.current = torch.zeros(n, 9, 7, device=device)
        self.out = wp.from_torch(self.current)
        self.total = torch.zeros(n, 9, device=device)
        self.horizontal = torch.zeros_like(self.total)
        self.position = torch.zeros(n, 9, 3, device=device)
        self.duration = torch.zeros_like(self.total)
        self.motor = motor
        self.power = torch.zeros(n, device=device)

    def sample(self, substep):
        if not substep:
            self.total.zero_()
            self.horizontal.zero_()
            self.position.zero_()
            self.power.zero_()
        if self.motor is not None:
            # Average positive mechanical power over every 5 ms physics step.
            tau = self.sim.data.actuator_force[:, self.motor.motor_ids]
            qd = self.sim.data.qvel[:, self.motor.robot.indexing.joint_v_adr]
            self.power.add_((tau * qd).relu().sum(-1), alpha=.25)
        self.current.zero_()
        d = self.sim.wp_data
        c = d.contact
        wp.launch(_contacts, dim=d.naconmax, device=c.geom.device, inputs=[
            self.sim.wp_model.opt.cone, c.frame, c.friction, c.dim, c.efc_address, c.worldid,
            d.efc.force, d.njmax, d.nacon, c.geom, self.groups, c.pos, self.out])
        force = self.current
        z = force[..., 2].abs()
        point = force[..., 3:6] / force[..., 6:].clamp_min(1e-6)
        self.position.copy_(torch.where((z > self.total)[..., None], point, self.position))
        self.total.copy_(torch.maximum(self.total, z))
        self.horizontal.copy_(torch.maximum(self.horizontal, force[..., :2].norm(dim=-1)))
        self.duration.copy_(torch.where(z > 1., self.duration + .005, 0.))
