"""ACP Table 3, Stage 1 only. Values are in SI units until the final dt factor."""
import math

import torch

from ..motion import CONTROL_DT
from ..rotations import rot_angle_sq, yaw_mat


def speed_limit(name):
    # tars_t_robot_resources/t_0_3_2_27dof/t_0_3_2_27dof.urdf, limit.velocity (rad/s)
    joint = name.removeprefix("left_").removeprefix("right_").removesuffix("_joint")
    if joint in ("hip_pitch", "hip_roll"):
        return 16.232
    if joint in ("hip_yaw", "knee", "waist_yaw"):
        return 16.092
    if joint in ("ankle_roll", "ankle_pitch", "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow"):
        return 9.555
    if joint in ("wrist_yaw", "wrist_pitch", "wrist_roll"):
        return 7.854
    raise ValueError(name)


def surface_match(centers, radii, box, height):
    """Closest capsule sample to the requested horizontal face (metres)."""
    x, y, z = centers.unbind(-1)
    if box.ndim == 2:
        box = box[:, None]
    dx, dy = x - box[:, :, None, 0], y - box[:, :, None, 1]
    c, s = box[:, :, None, 6].cos(), box[:, :, None, 6].sin()
    ox = ((dx*c + dy*s).abs() - box[:, :, None, 3]).relu()
    oy = ((dy*c - dx*s).abs() - box[:, :, None, 4]).relu()
    dz = z - radii - height[..., None]
    distance2 = dz.square() + (height[..., None] > 0.001) * (ox.square() + oy.square())
    # Route gradients via the winning index. A recomputed float equality
    # mask in compiled amin backward can be empty after FMA rounding.
    return torch.exp(-distance2.min(-1).values / .04**2)


def weighted_terms(state, ref, xyz, ref_xyz, acc, support, active, actions, torques, limits, label_weight=5.):
    """All nine link origins are supervised, including during swing."""
    p, r, v, w, q, qd = state
    rp, rr, rv, rw, rq, rqd = ref
    a, prev, prev2 = actions
    raw, applied = torques
    lo, hi, vmax = limits
    moving = (rv.norm(dim=-1) > .1).float()
    local = (xyz - p[:, None]) @ yaw_mat(r) - (ref_xyz - rp[:, None]) @ yaw_mat(rr)
    dq = (q - rq + math.pi).remainder(2 * math.pi) - math.pi

    def sq(x):
        return x.square().sum(-1)

    return {
        "track_base_pos": 3 * torch.exp(-moving * sq(p-rp)/.5**2 - rot_angle_sq(r, rr)),
        "track_base_vel": torch.exp(-sq(v-rv) - sq(w-rw)/3**2),
        "track_joint_pos": 2.5 * torch.exp(-sq(dq)/2**2),
        "track_joint_vel": .5 * torch.exp(-sq(qd-rqd)/10**2),
        "track_contact_label": label_weight * (support * (2 * active.float() - 1)).mean(-1),
        "track_contact_pos_base": 2 * torch.exp(-sq(local).sum(-1)),
        "track_contact_pos_global": torch.exp(-moving * sq(xyz-ref_xyz).sum(-1)),
        "action_rate": -.1 * sq(a-prev),
        "action_rate_2nd": -.05 * sq(a-2*prev+prev2),
        "joint_torque": -1e-5 * sq(applied),
        "torque_limits": -.001 * (raw-applied).abs().sum(-1),
        "dof_pos_limits": -10 * ((lo-q).relu() + (q-hi).relu()).sum(-1).clamp_max(30),
        "dof_vel_limits": -(qd.abs()-.9*vmax).clamp(0, 1).sum(-1),
        "contact_acc": -.01 * acc.norm(dim=-1).sum(-1).clamp_max(1e4),
    }


class PaperReward:
    @torch.no_grad()
    def __init__(self, stage, robot, layout, *, label_weight=5., surface_only=False):
        self.m = m = stage.m
        self.ids = stage.labels.sites.ids
        self.active = stage.labels.active
        self.label_weight = label_weight
        self.surface_only = surface_only
        if surface_only:
            self.sites = stage.labels.sites
            self.height = stage.labels.xyz[..., 2]
            self.face = stage.labels.face
        self.limits = (stage.mdp.soft_lo, stage.mdp.soft_hi,
                       m.q.new_tensor([speed_limit(n) for n in robot.joint_names]))
        self.q0 = m.q.new_tensor(robot.default_joint_pos_list())
        self.alpha = m.q.new_tensor(robot.action_scale_list())
        acts = robot.robot_cfg().articulation.actuators
        assert [a.target_names_expr[0] for a in acts] == list(robot.joint_names)
        self.kp = m.q.new_tensor([a.stiffness for a in acts])
        self.kd = m.q.new_tensor([a.damping for a in acts])
        self.effort = m.q.new_tensor([a.effort_limit for a in acts])
        self.kp_slice, self.kd_slice = layout.slices.get("kp"), layout.slices.get("kd")
        self.ref_xyz = torch.cat([m.bodies(f)[0][:, self.ids]
                                  for f in torch.arange(m.num_frames, device=m.q.device).split(16384)])

    def torque(self, a, xi, q, qd):
        kp = self.kp if self.kp_slice is None else self.kp * xi[:, self.kp_slice]
        kd = self.kd if self.kd_slice is None else self.kd * xi[:, self.kd_slice]
        target = self.q0 + xi[:, 1:1+a.shape[-1]] + self.alpha * a
        return kp * (target - q) - kd * qd

    def reward(self, state, f, a, prev, prev2, initial, xi, prediction=None, measured=None, motor=None):
        # Time-major flat batch. Prefix with the actual B initial states so that
        # differences always compare consecutive ticks of the SAME trajectory.
        batch = initial[0].shape[0]
        seq = tuple(torch.cat((x, y)) for x, y in zip(initial, state))
        pos, rot, vel, _ = self.m.kin.forward(*seq)
        vel = vel[:, self.ids]
        acc = (vel[batch:] - vel[:-batch]) / CONTROL_DT
        if measured is None:
            # Conditional expectation of the binary label term. The calibrated
            # WM logit predicts whether peak |Fz| exceeded 1 N this tick.
            support = prediction[:, :9].float().sigmoid()
            # WM resolves 20 ms ticks. Approximate the state entering substep 4.
            q, qd = (torch.lerp(x[:-batch], x[batch:], .75) for x in seq[4:])
            raw = self.torque(a, xi, q, qd)
            applied = raw.clamp(-self.effort, self.effort)
        else:
            support = (measured > 1.).float()
            raw = self.torque(a, xi, *motor[:2])
            applied = motor[2]
        xyz, active = pos[batch:, self.ids], self.active[f]
        if self.surface_only:
            # Same positional gate in simulation and differentiable imagination.
            centers = xyz[:, :, None] + self.sites.xyz @ rot[batch:, self.ids].transpose(-1, -2)
            # Each reference body can be on a different tread.
            tread = self.m.terrain_boxes[self.m.clip_id[f][:, None], self.face[f].long()]
            match = surface_match(centers, self.sites.r, tread, self.height[f])
            support = torch.where(active, support * match, support)
        terms = weighted_terms(state, self.m.ref_state(f), xyz, self.ref_xyz[f],
                               acc, support, active, (a, prev, prev2), (raw, applied), self.limits, self.label_weight)
        return CONTROL_DT * sum(terms.values())
