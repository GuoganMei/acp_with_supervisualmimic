"""Aggregate upward support load in the MuJoCo Warp solver, not from geometry."""
import torch
import warp as wp
from mujoco_warp._src.support import contact_force_fn, vec5

from .geometry import geom_groups


@wp.kernel
def _accumulate(cone: int, frame: wp.array[wp.mat33], friction: wp.array[vec5],
                dim: wp.array[int], address: wp.array2d[int], world: wp.array[int],
                force: wp.array2d[float], njmax: int, count: wp.array[int],
                geom: wp.array[wp.vec2i], groups: wp.array[int], signed: int, out: wp.array2d[float]):
    i = wp.tid()
    if i >= count[0]:
        return
    a = groups[geom[i][0]]
    b = groups[geom[i][1]]
    if wp.min(a, b) != -2 or wp.max(a, b) < 0:
        return
    w = world[i]
    f = contact_force_fn(cone, frame, friction, dim, address, force, njmax, count, w, i, True)
    # Force is exerted on geom2.
    z = wp.where(a == -2, f[2], -f[2])
    # Mode 2 trains the WM on upward support, excluding friction on walls.
    # Orient the contact normal from the environment towards the body.
    if signed == 2:
        nz = wp.where(a == -2, frame[i][0, 2], -frame[i][0, 2])
        if nz < 0.5:
            return
    wp.atomic_add(out, w, wp.max(a, b), wp.where(signed == 1, z, wp.max(z, 0.0)))


class Support:
    def __init__(self, sim, num_envs, device, peak=False, surface_only=False):
        self.sim = sim
        self.groups = wp.array(geom_groups(sim.mj_model), dtype=wp.int32, device=device)
        self.total = torch.zeros(num_envs, 9, device=device)
        self.peak = peak
        self.mode = 2 if surface_only else int(peak)
        self.current = torch.zeros_like(self.total) if peak else self.total
        self.out = wp.from_torch(self.current)

    def sample(self, substep):
        if substep == 0:
            self.total.zero_()
        if self.peak:
            self.current.zero_()
        d = self.sim.wp_data
        c = d.contact
        wp.launch(_accumulate, dim=d.naconmax, device=d.contact.geom.device, inputs=[
            self.sim.wp_model.opt.cone, c.frame, c.friction, c.dim, c.efc_address, c.worldid,
            d.efc.force, d.njmax, d.nacon, c.geom, self.groups, self.mode, self.out])
        if self.peak:
            # Net vertical force per link, then max magnitude over this tick.
            self.total.copy_(torch.maximum(self.total, self.current.abs()))
