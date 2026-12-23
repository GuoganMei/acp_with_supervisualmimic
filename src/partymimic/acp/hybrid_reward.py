"""G: PartyMimic rigid-body tracking plus ACP surface support, same in sim and imagination."""
import math

import torch

from ..motion import CONTROL_DT
from ..rotations import mm3, mv3, rot_angle_sq, yaw_mat
from .paper_reward import surface_match


class HybridReward:
    surface_only = True

    @torch.no_grad()
    def __init__(self, stage, *, label_weight=2.5):
        self.m = m = stage.m
        self.cfg = stage.mdp.cfg
        self.lo, self.hi = stage.mdp.soft_lo, stage.mdp.soft_hi
        self.sites = stage.labels.sites
        self.ids = self.sites.ids
        self.active = stage.labels.active
        self.face = stage.labels.face
        self.height = stage.labels.xyz[..., 2]
        self.label_weight = label_weight
        self.flat_no_contact = False
        self.step_max = CONTROL_DT * (4 + 1.5 + 1 + label_weight + 1 + .25)
        # Reuse reference FK for all actors and physics samples, without mutating MotionLib.
        n = len(m.kin.tracked_idx)
        self.reference = tuple(m.q.new_empty(m.num_frames, n, *shape)
                               for shape in ((3,), (3, 3), (3,), (3,)))
        for f in torch.arange(m.num_frames, device=m.q.device).split(16384):
            for dst, src in zip(self.reference, m.bodies(f)):
                dst[f] = src

    def mimic_terms(self, state, ref, bodies, reference):
        """L's imitation terms, independent of the contact curriculum and regularization."""
        c = self.cfg
        p, r, _, _, q, _ = state
        rp, rr, _, _, rq, _ = ref
        bp, br, bv, bw = bodies
        mp, mr, mv, mw = reference
        # Same XY/yaw re-anchoring and unrotated world velocities as MDP.reward.
        dr = yaw_mat(mm3(r, rr.transpose(-1, -2)))[:, None]
        anchor = torch.cat((p[:, :2], rp[:, 2:3]), -1)
        local_p = anchor[:, None] + mv3(dr, mp - rp[:, None])
        local_r = mm3(dr, mr)
        dq = (q - rq + math.pi).remainder(2 * math.pi) - math.pi

        def sq(x):
            return x.square().sum(-1)

        return {
            "body_pos": torch.exp(-sq(bp - local_p).mean(-1) / c.body_pos_std**2),
            "body_ori": torch.exp(-rot_angle_sq(local_r, br).mean(-1) / c.body_ori_std**2),
            "body_linvel": torch.exp(-sq(bv - mv).mean(-1) / c.body_linvel_std**2),
            "body_angvel": torch.exp(-sq(bw - mw).mean(-1) / c.body_angvel_std**2),
            "root_pos": torch.exp(-sq(p - rp) / c.root_pos_std**2),
            "root_ori": .5 * torch.exp(-rot_angle_sq(r, rr) / c.root_ori_std**2),
            "joint_pos": torch.exp(-sq(dq) / 4.),
        }

    def terms(self, state, f, a, prev, prev2, prediction=None, measured=None, *, bodies=None, imitation=None):
        m = self.m
        q = state[4]
        ref = m.ref_state(f)
        rv = ref[2]
        if bodies is None:
            bodies = m.kin.forward(*state)
        bp, br, bv, _ = bodies
        reference = tuple(x[f] for x in self.reference)
        mp = reference[0]
        xyz = bp[:, self.ids]
        active = self.active[f]
        support = prediction[:, :9].float().sigmoid() if measured is None else (measured > 1.).float()
        centers = xyz[:, :, None] + self.sites.xyz @ br[:, self.ids].transpose(-1, -2)
        match = surface_match(centers, self.sites.r, m.terrain_boxes[m.clip_id[f][:, None], self.face[f].long()], self.height[f])
        support = torch.where(active, support * match, support)
        moving = (rv.norm(dim=-1) > .1).float()

        def sq(x):
            return x.square().sum(-1)

        # Only the slip kernel. ACP already scores the contact state of both feet.
        slip = sq(bv[:, self.ids[:2], :2])
        terms = {
            **(self.mimic_terms(state, ref, bodies, reference) if imitation is None else imitation),
            "contact_label": self.label_weight * (support * (2 * active.float() - 1)).mean(-1),
            "contact_global": torch.exp(-moving * sq(xyz - mp[:, self.ids]).sum(-1)),
            "foot_slip": .25 * (active[:, :2] * torch.exp(-slip / .3**2)).mean(-1),
            "action_rate": -.1 * sq(a - prev),
            "action_rate_2nd": -.02 * sq(a - 2 * prev + prev2),
            "joint_limit": -2 * ((self.lo - q).relu() + (q - self.hi).relu()).sum(-1),
        }

        if self.flat_no_contact:
            terrain = m.clip_has_terrain[m.clip_id[f]]
            for key in ("contact_label", "contact_global", "foot_slip"):
                terms[key] = torch.where(terrain, terms[key], 0.)
        return terms

    def reward(self, state, f, a, prev, prev2, initial, xi, prediction=None, measured=None, motor=None):
        return CONTROL_DT * sum(self.terms(state, f, a, prev, prev2, prediction, measured).values())
