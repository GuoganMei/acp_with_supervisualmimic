"""ACP Table 3 on physical samples and differentiable PartyMimic imagination."""
import torch

from . import h_study
from torch.nn import functional as F

from .goals import heading_error, goal_failure
from .paper_reward import PaperReward, weighted_terms
from .stage1 import contact_loss
from ..motion import CONTROL_DT
from ..rotations import yaw_mat

CONTACT = ("track_contact_label", "track_contact_pos_base", "track_contact_pos_global")
MIMIC = ("track_base_pos", "track_base_vel", "track_joint_pos", "track_joint_vel")
GOAL_SCALE = 8.5 / 61.5  # match attainable one-tick returns across separate value heads


def xy_distance(point, target):
    # A smooth radius keeps the gradient finite at the target.
    return ((point - target).square().sum(-1) + .10**2).sqrt()


@torch.no_grad()
def reference_advance(motion):
    """Offline pacing cue, never an actor input. Use one fixed goal even across label changes."""
    pos, target = motion.root_p[:, :2], motion.goal_xy_w
    f = torch.arange(len(pos), device=pos.device)
    future = torch.minimum(f + 25, motion.clip_end[motion.clip_id])
    return (xy_distance(pos, target) - xy_distance(pos[future], target)) / (25 * CONTROL_DT)


def goal_progress(before, after, target, reference_after, advance):
    """Bounded Stage 2 shaping in units per second. Both distances use the pre-action goal.

    Standing still earns no progress. Reverse motion costs as much as matching forward motion
    earns. Cap the upside at a reference-dependent pace, without demanding fast hand supports
    or forward travel through a pivot. The lag term has a 10 cm tolerance and never pays for
    getting ahead of the reference. All operands are in world XY.
    """
    target = target.detach()
    after_distance = xy_distance(after, target)
    speed = (xy_distance(before, target) - after_distance) / CONTROL_DT
    pace = advance.detach()
    moving = ((pace - .06) / .19).clamp(0., 1.)
    cap = (1.35 * pace + .10).clamp(.25, 1.50)
    progress = torch.minimum(speed.clamp_min(-1.50), cap) * moving / 1.50
    lag = (after_distance - xy_distance(reference_after.detach(), target) - .10).clamp_min(0.)
    return .75 * progress - .25 * lag.square() / (lag.square() + .40**2)


def command_error(state, commands, alive, flat):
    """Optional PartyMimic joystick regularizer, separate from Table 3 and critic targets.

    Penalize velocity bias over a live imagined window, allowing within-stride
    oscillations. World-frame angular velocity is projected onto gravity's axis.
    Commands, eligibility and survival are fixed labels during backpropagation.
    """
    _, rotation, velocity, angular = state[:4]
    local = (velocity[:, None] @ yaw_mat(rotation)).squeeze(1)
    measured = torch.cat((local[:, :2], angular[:, 2:3]), -1).view(*alive.shape, 3)
    weight = alive.detach()[:, :, None]
    bias = ((measured - commands.detach()) * weight).sum(0) / weight.sum(0).clamp_min(1)
    vx, vy, wz = bias.unbind(-1)
    # Scales in m/s, m/s, rad/s. Linear tails bound the influence of outliers.
    error = (1 + (vx/.5).square() + (vy/.35).square() + (wz/.65).square()).sqrt() - 1
    return torch.where(flat, error, 0.)


def planned_contact(executed, plan):
    mask = plan.ne(0).any(-1)
    squared = (executed - plan).square().sum(-1)
    return 1.5 * torch.exp(-(squared * mask).sum(-1) / mask.sum(-1).clamp_min(1))


def goal_terms(state, route, support, q0, torso_rot, torso_w, feet_v, stumble, held, imagine, *, xy_goal=False):
    """Direct force tests in simulation. In imagination the WM predicts each binary event."""
    p, rot, v, _, q, _ = state
    delta = route[:, :3] - p
    d = delta[:, :2].norm(dim=-1)
    toward = (v[:, :2] * delta[:, :2]).sum(-1) / d.clamp_min(1e-5)
    stairs = route[:, 5] == 2
    box = route[:, 5] == 1
    speed_limit = torch.where(stairs, .8, 2.)

    def gate(x, width):
        # Keep the actual table's thresholds in the forward pass. Use a
        # local sigmoid derivative so a velocity change can affect the return.
        hard = (x > 0).float()
        if not imagine:
            return hard
        soft = (x / width).sigmoid()
        return hard + (soft - soft.detach())

    close = gate(.5 - d, .12)
    upright = gate(.2 - delta[:, 2].abs(), .05)
    facing = torch.ones_like(close) if xy_goal else gate(.5 - heading_error(rot, route).abs(), .15)
    moving = gate(toward - .1, .15) * gate(speed_limit - v[:, :2].norm(dim=-1) + 1e-7, .10)
    stand = (1 - support[:, :2].mean(-1)) + 1 - rot[:, 2, 2].square() + (q - q0).abs().mean(-1)
    return {
        "move2goal": 40 * ((1 - close) * moving + close),
        "standatgoal": 20 * close * upright * facing * torch.exp(-stand / 3),
        # T3 terrain masks: allow deliberate prone support during a vault.
        "flat_orientation": -10 * (~box) * torso_rot[:, 2, :2].square().sum(-1),
        "stumbling": -10 * (~box) * stumble[:, :2].sum(-1),
        "slippage": -10 * (held[:, :2] * gate(feet_v.norm(dim=-1) - .5, .08)).sum(-1),
        "ang_vel_xy": -.1 * torso_w[:, :2].square().sum(-1),
    }


def style_labels(sensor):
    return torch.cat((sensor.horizontal > 1.1 * sensor.total + 1., sensor.duration > .026), -1)


def auxiliary_loss(prediction, support, mask):
    base = contact_loss(prediction[..., :18], support[..., :9], mask)
    if prediction.shape[-1] == 18:
        return base
    loss = F.binary_cross_entropy_with_logits(prediction[..., 18:], support[..., 9:], reduction="none")
    return base + (loss.mean(-1) * mask).sum() / mask.shape[0]


class PostReward(PaperReward):
    step_max = .30

    def __init__(self, stage, robot, layout):
        super().__init__(stage, robot, layout)
        self.task = stage
        self.h_rebase = getattr(stage, "study", None) in h_study.ALIGNED
        self.h_hybrid = getattr(stage, "study", None) in h_study.FLAT_HYBRID
        self.flat_reference_reward = getattr(getattr(stage, "args", None), "acp_flat_reference_reward", False)
        self.goal_progress_weight = getattr(getattr(stage, "args", None), "acp_goal_progress_weight", 0.)
        if self.goal_progress_weight:
            if stage.stage != 2 or not stage.xy_goal:
                raise ValueError("Goal progress is only defined on Stage 2 XY references")
            self.advance = reference_advance(self.m)
            print(f"ACP Stage 2 XY progress weight {self.goal_progress_weight:g}", flush=True)
        self.l_mimic = None
        if getattr(stage, "variant", None) == "l_body":
            from .hybrid_reward import HybridReward
            self.l_mimic = HybridReward(stage)
            if self.h_hybrid or getattr(stage, "study", None) == "H5":
                # Index tensors must be device resident during physical CUDA graph capture.
                self.l_mimic.ids = torch.as_tensor(self.l_mimic.ids, device=stage.m.q.device)
        self.ids = torch.tensor(self.ids, device=stage.m.q.device)
        self.torso = robot.tracked_bodies.index("waist_yaw_link")

    def reward(self, state, f, a, prev, prev2, initial, xi, prediction=None, measured=None, motor=None):
        task = self.task
        if task.goals is None:
            route, goal, events = None, None, None
        else:
            route, goal = task.goals.route, task.goals.is_goal
            events = style_labels(task.sensor).float()
        return self.compute(state, f, a, prev, prev2, initial, xi, task.plan_world, route, goal,
                            measured=measured, motor=motor, events=events)

    def compute(self, state, f, a, prev, prev2, initial, xi, world_target, route, goal,
                prediction=None, measured=None, motor=None, events=None):
        batch = initial[0].shape[0]
        seq = tuple(torch.cat((x, y)) for x, y in zip(initial, state))
        pos, rot, vel, omega = self.m.kin.forward(*seq)
        hand_vel = vel[:, self.ids]
        acc = (hand_vel[batch:] - hand_vel[:-batch]) / CONTROL_DT
        xyz = pos[batch:, self.ids]
        if measured is None:
            support = prediction[:, :9].float().sigmoid()
            q, qd = (torch.lerp(x[:-batch], x[batch:], .75) for x in seq[4:])
            raw = self.torque(a, xi, q, qd)
            applied = raw.clamp(-self.effort, self.effort)
            if route is not None:
                events = prediction[:, 18:].float().sigmoid()
        else:
            support = (measured > 1.).float()
            raw = self.torque(a, xi, *motor[:2])
            applied = motor[2]
        ref = self.m.ref_state(f)
        terms = weighted_terms(state, ref, xyz, self.ref_xyz[f], acc, support, self.active[f],
                               (a, prev, prev2), (raw, applied), self.limits)
        if self.l_mimic is None:
            mimic = sum(terms[k] for k in MIMIC)
        else:
            bodies = tuple(t[batch:] for t in (pos, rot, vel, omega))
            target_bodies = tuple(t[f] for t in self.l_mimic.reference)
            imitation = self.l_mimic.mimic_terms(state, ref, bodies, target_bodies)
            mimic = sum(imitation.values())
        regularization = sum(v for k, v in terms.items() if k not in CONTACT and k not in MIMIC)
        p, r = state[:2]
        h = yaw_mat(r)
        target = torch.where(world_target[..., 3:] > 0, (world_target[..., :3] - p[:, None]) @ h, 0.)
        planned = planned_contact((xyz - p[:, None]) @ h, target)
        if self.h_rebase:
            # The plan was selected before this transition. Do not change its meaning
            # on the first tick with a new goal or cross the previous clip boundary.
            issued = torch.maximum(f-1, self.m.clip_start[self.m.clip_id[f]])
            planned = h_study.plan_score(planned, target, state, support, h_study.stationary(self.m, issued))
        eta = self.task.eta_rew
        if self.flat_reference_reward:
            # Replay batches mix terrains. Use the clip at this step, never the lane number.
            eta = eta * self.m.clip_has_terrain[self.m.clip_id[f]]
        reward = mimic + regularization + (1-eta) * sum(terms[k] for k in CONTACT) + eta * planned
        if getattr(self.task, "flat_no_contact", False):
            # Keep ordinary Stage 2 regularizers. Remove the contact-site acceleration
            # cost as well as the reference and planned contact rewards on flat clips.
            flat_reward = mimic + sum(v for k, v in terms.items()
                                      if k not in CONTACT and k not in MIMIC and k != "contact_acc")
            reward = torch.where(self.m.clip_has_terrain[self.m.clip_id[f]], reward, flat_reward)
        if self.h_hybrid:
            surface = self.task.sensor.surface.total if measured is not None else None
            original = self.l_mimic.terms(state, f, a, prev, prev2, prediction, surface,
                                          bodies=bodies, imitation=imitation)
            reward = torch.where(self.m.clip_has_terrain[self.m.clip_id[f]], reward, sum(original.values()))
        if self.goal_progress_weight:
            # The physical simulator and the time-major imagined batch both supply
            # post-transition indices. At an episode start never read another clip.
            frame = torch.maximum(f - 1, self.m.clip_start[self.m.clip_id[f]])
            extra_xy = goal_progress(seq[0][:-batch, :2], p[:, :2], self.m.goal_xy_w[frame],
                                     ref[0][:, :2], self.advance[frame])
            reward = reward + self.goal_progress_weight * extra_xy
        if route is not None:
            extra = goal_terms(state, route, support, self.q0, rot[batch:, self.torso], omega[batch:, self.torso],
                               hand_vel[batch:, :2], *events.chunk(2, -1), measured is None,
                               xy_goal=getattr(self.task, "xy_goal", False))
            # Only the goal head sees this unit conversion. No reference term survives masking.
            reward = torch.where(goal, GOAL_SCALE * (regularization + planned + sum(extra.values())), reward)
        return CONTROL_DT * reward

    def imagination(self, state, f, a, prev, prev2, initial, xi, target, route, goal, prediction):
        reward = self.compute(state, f, a, prev, prev2, initial, xi, target, route, goal, prediction=prediction)
        height = (self.m.root_p[f, 2] - state[0][:, 2]).abs() / self.task.mdp.cfg.term_height
        tilt = (self.m.root_R[f, 2, 2] - state[1][:, 2, 2]).abs() / self.task.mdp.cfg.term_tilt
        failure = torch.sigmoid((torch.maximum(height, tilt) - 1) / .05)
        if route is not None:
            failure = torch.where(goal, goal_failure(state, self.task.boxes(xi), True), failure)
        return reward, failure
