"""Stage 1 contact tracker and optional reference encoder for joint training."""
import torch
from torch import nn
from torch.nn import functional as F

from ..networks import RunningNorm, mlp, run_mlp
from ..rotations import yaw_mat, rot_angle_sq
from ..terrain import top
from .commands import reference_command


def reference_lanes(env_ids):
    # Balance the flat/box pools and the even/odd CSI split within the box pool.
    return env_ids.remainder(4) < 2


class Tracker(nn.Module):
    def __init__(self, reference_dim=0, *, command_dim=3, hidden=(512, 256, 128)):
        super().__init__()
        if command_dim not in (2, 3) or (reference_dim and command_dim != 3):
            raise ValueError("Use XY or velocity for the single tracker, velocity for the legacy dual tracker")
        self.obs_norm = RunningNorm(87)
        self.reference_dim = reference_dim
        if reference_dim:
            self.reference_norm = RunningNorm(reference_dim)
            self.reference_encoder = mlp(reference_dim + 3, [256, 128], 32)
            self.contact_encoder = mlp(528, [256, 128], 32)
            self.decoder = mlp(5 * 87 + 3 + 32, [512, 256, 128], 27)
        else:
            # ACP contact tracker: five T3 observations, height crop, nine XYZ targets and command.
            self.net = mlp(5 * 87 + 63 + 9 * 3 + command_dim, list(hidden), 27)
        grid = torch.stack(torch.meshgrid(torch.arange(-8, 9), torch.arange(-5, 6), indexing="ij"), -1)
        self.register_buffer("grid", grid.float() * .1)

    def inputs(self, state, box, xyz, valid, cmd):
        p, r = state[:2]
        h = yaw_mat(r)
        local = (xyz - p[:, None]) @ h
        visible = valid & (local[..., 0].abs() <= .8) & (local[..., 1].abs() <= .5)
        plan = torch.where(visible[..., None], local, 0.)
        # Central 9 x 7 crop of the 17 x 11 planner map, x-major.
        xy = p[:, None, :2] + self.grid[4:13, 2:9].reshape(63, 2) @ h[:, :2, :2].transpose(1, 2)
        height = top(box[:, None] if box.ndim == 2 else box, xy[..., 0], xy[..., 1]) - p[:, 2:3]
        return height, plan, cmd

    def forward(self, history, state, box, xyz, valid, cmd):
        context, contact = self.contact_features(history, state, box, xyz, valid, cmd)
        if not self.reference_dim:
            return run_mlp(self.net, contact)
        return self.decode(context, run_mlp(self.contact_encoder, contact))

    def contact_features(self, history, state, box, xyz, valid, cmd):
        height, plan, _ = self.inputs(state, box, xyz, valid, cmd)
        proprio = self.obs_norm(history).flatten(1)
        context = torch.cat((proprio, cmd), -1)
        contact = torch.cat((proprio, height, plan.flatten(1), cmd), -1)
        return context, contact

    def encode_reference(self, goal, cmd):
        return run_mlp(self.reference_encoder, torch.cat((self.reference_norm(goal), cmd), -1))

    def decode(self, context, latent):
        return run_mlp(self.decoder, torch.cat((context, latent), -1))

    def reference_action(self, history, goal, cmd):
        context = torch.cat((self.obs_norm(history).flatten(1), cmd), -1)
        return self.decode(context, self.encode_reference(goal, cmd))

    def mixed(self, history, state, box, xyz, valid, cmd, goal, use_reference, *, align=False):
        context, contact = self.contact_features(history, state, box, xyz, valid, cmd)
        ref_latent = self.encode_reference(goal, cmd)
        contact_latent = run_mlp(self.contact_encoder, contact)
        action = self.decode(context, torch.where(use_reference[:, None], ref_latent, contact_latent))
        alignment = None
        if align:
            # Compare at the contact branch's own state, without giving the auxiliary loss
            # a gradient through that state or through the reference encoder.
            student_latent = run_mlp(self.contact_encoder, contact.detach())
            mse = (student_latent - ref_latent.detach()).square().mean(-1)
            alignment = torch.where(use_reference, 0., mse)
        return action, alignment


def contact_loss(prediction, load, mask):
    logits, raw = prediction.chunk(2, -1)
    present = (load > 1.).float()
    # Balance rare positives without shifting the calibrated logit threshold.
    weight = 1 + 3 * present
    bce = F.binary_cross_entropy_with_logits(logits + 1.38629436, present, reduction="none")
    huber = F.smooth_l1_loss(F.softplus(raw), torch.log1p(load / 50.), reduction="none")
    return (((bce + huber) * weight).mean(-1) * mask).sum() / mask.shape[0]


def contact_terms(geometry, target, active, p, r, rp, rr, prediction=None, measured=None):
    gap, deep, body, normal, vel = geometry
    if measured is None:
        logits, raw = prediction.chunk(2, -1)
        # Probability of upward load in the last transition, constrained by
        # present geometry. A side wall alone cannot earn a support bonus.
        prob = logits.sigmoid()
        load = F.softplus(raw)
        touching = ((.012 - gap) / .005).sigmoid()
        confidence = .5 + .35 * prob + .15 * torch.tanh(load * 3)
        support = touching * confidence * ((normal[..., 2] - .20) / .08).sigmoid()
    else:
        support = (measured > 1.).float()
    delta = body - target
    local = (body - p[:, None]) @ yaw_mat(r) - (target - rp[:, None]) @ yaw_mat(rr)
    # Normalize positive and negative groups separately so all-air is not a shortcut.
    mask = active.float()
    count = mask.sum(-1).clamp_min(1.)
    def mean_on(x):
        return (mask * x).sum(-1) / count
    wrong = ((1-mask) * support).sum(-1) / (9-mask.sum(-1)).clamp_min(1.)
    label = mean_on(support * torch.exp(-delta[..., 2].square() / .06**2)) - wrong
    local_score = mean_on(torch.exp(-local.square().sum(-1) / .10**2))
    close = torch.exp(-delta[..., :2].square().sum(-1) / .12**2 - delta[..., 2].square() / .03**2)
    far = 1 / (1 + delta.square().sum(-1) / .25**2)
    world_score = mean_on(.7 * close + .3 * far)
    vn = (vel * normal).sum(-1)
    slip = (vel - vn[..., None] * normal).square().sum(-1)
    motion = (support * (slip.clamp_max(2.) + (-vn - .5).relu().square().clamp_max(4.))).sum(-1)
    penetration = ((-deep - .003).relu() / .02).square().clamp_max(9.).sum(-1)
    return 5 * label + 2 * local_score + world_score - .2 * motion - .3 * penetration


class Stage1:
    def __init__(self, robot, mdp, horizon, *, csi_envs=0, post_envs=0, subset=None, obstacle_only=False):
        from .chair import VERSIONS
        from .labels import Labels
        self.m = m = mdp.motion
        self.mdp = mdp
        self.labels = Labels(robot, m)
        self.horizon = horizon
        self.obstacle_only = obstacle_only
        stairs = m.terrain_boxes[:, 1, 2] > -9
        self.box = torch.where(m.clip_has_terrain & ~stairs)[0]
        # A chair and a six-step staircase both have six boxes. Split by clip identity.
        self.sit = ()
        names = getattr(m, "names", ())
        chairs = [i for i, name in enumerate(names) if name in VERSIONS]
        if len(chairs) > 1:
            raise ValueError("Choose a single chair reference per ACP training library")
        if chairs and (subset or int(stairs.sum()) > 1):
            chair = chairs[0]
            pool_envs = post_envs or csi_envs
            if not stairs[chair] or not pool_envs or pool_envs % 16:
                raise ValueError("Mixed chair training requires multi-box terrain and balanced lanes")
            stairs[chair] = False
            self.sit = (chair,)
            self.obstacle_start = 0 if obstacle_only else pool_envs // 2
        self.stairs = torch.where(stairs)[0]
        if len(self.stairs) and csi_envs % 16:
            raise ValueError("Three-way ACP sampling needs CSI environments divisible by 16")
        if self.sit:
            print("ACP pools flat box stairs sit", int((~m.clip_has_terrain).sum()), len(self.box),
                  len(self.stairs), len(self.sit), flush=True)
        else:
            print("ACP pools flat box stairs", int((~m.clip_has_terrain).sum()), len(self.box), len(self.stairs), flush=True)
        self.flat = torch.where(~m.clip_has_terrain)[0]
        self.flat_only = subset == "flat_only"
        if self.flat_only:
            if post_envs or csi_envs or len(self.flat) != len(m.clip_len):
                raise ValueError("Expected only flat clips without CSI in Stage 1")
        elif subset is not None:
            if (subset not in ("no_box", "flat_sit") or post_envs or not csi_envs
                    or len(self.box) or not self.sit or bool(len(self.stairs)) != (subset == "no_box")):
                raise ValueError("Stage 1 subset disagrees with the motion library")
        if obstacle_only and (len(self.flat) or not len(self.box) or not len(self.stairs) or not self.sit):
            raise ValueError("Expected obstacle clips only, with box, stairs and chair")
        if (not obstacle_only and not len(self.flat)) or (not len(self.box) and subset is None) or m.clip_len.min() <= horizon + 1:
            raise ValueError("Need both pools with clips longer than rollout")
        self.progress = m.q.new_tensor(.90)
        self.phase = None
        if csi_envs:
            # Same split as terrain_flat_split: even lanes in the terrain half.
            ids = torch.arange(csi_envs, device=m.q.device)
            self.focus = (ids >= (0 if obstacle_only else csi_envs // 2)) & (ids % 2 == 0)
            self.phase = m.q.new_full((csi_envs,), .90)
            self.milestone = m.clip_start + ((m.clip_len - 1) * 99 + 99) // 100
        self.stats = m.q.new_zeros(2)
        self.diag = m.q.new_zeros(3)
        self.wm_loss = m.q.new_zeros(())

    def frames(self, env_ids, group):
        m, dev = self.m, self.m.q.device
        sh = env_ids.shape
        def draw(pool):
            return pool[torch.randint(len(pool), sh, device=dev)]
        if getattr(self, "flat_only", False):
            clip = draw(self.flat)
            start = m.clip_start[clip]
            last = m.clip_end[clip] - self.horizon
            f = start + ((last - start) * torch.rand(sh, device=dev)).long()
            return f, m.frame_bin[f]
        # Bit 2 selects obstacle independently of encoder (bit 1) and CSI (bit 0).
        if not len(self.box):
            # The two ablations remove the box files entirely. Allocate whole
            # groups of four so each retained task has both encoders and CSI.
            obstacle = torch.full_like(env_ids, self.sit[0])
            if len(self.stairs):
                stair_lane = ((env_ids - self.obstacle_start) // 4) % 2 == 0
                obstacle = torch.where(stair_lane, draw(self.stairs), obstacle)
        elif getattr(self, "sit", ()):
            # Keep all four combinations of CSI and encoder together per task.
            obstacle = draw(self.box)
            task = ((env_ids - self.obstacle_start) // 4) % 3
            obstacle = torch.where(task == 1, draw(self.stairs), obstacle)
            obstacle = torch.where(task == 2, self.sit[0], obstacle)
        elif len(self.stairs):
            obstacle = torch.where(env_ids % 8 < 4, draw(self.box), draw(self.stairs))
        else:
            obstacle = draw(self.box)
        clip = obstacle if getattr(self, "obstacle_only", False) else torch.where(group.bool(), obstacle, draw(self.flat))
        start = m.clip_start[clip]
        last = m.clip_end[clip] - self.horizon
        lo, hi = self.interval(clip)
        sampler = getattr(self, "start_sampler", None)
        u = torch.rand(sh, device=dev)
        # Backward curriculum on the obstacle itself. Keep random starts for
        # approach, departure, and to avoid starving the WM of early poses.
        focus = (group > 0) & (env_ids % 2 == 0)
        if self.phase is not None:
            # CSI advances on the full clip clock. Reserve a complete horizon
            # even for a lane currently requesting the last 1% of a short clip.
            offset = ((m.clip_len[clip] - 1) * self.phase[env_ids]).round().long()
            f = torch.where(focus, torch.minimum(start + offset, last), start + ((last-start)*u).long())
            if sampler is not None:
                use_start = ~group.bool() & sampler.start_lane[env_ids]
                f = torch.where(use_start, sampler.sample(env_ids), f)
            return f, m.frame_bin[f]
        phase = (self.progress + .1 * (u - .5)).clamp(0, 1)
        f = torch.where(focus, lo + ((hi-lo)*phase).long(), start + ((last-start)*u).long())
        return f, m.frame_bin[f]

    def interval(self, clip):
        m = self.m
        first, last = self.labels.spans[clip].unbind(-1)
        return torch.maximum(first - 100, m.clip_start[clip]), torch.minimum(last + 50, m.clip_end[clip]-self.horizon)

    def observe(self, out):
        m = self.m
        if getattr(self, "start_sampler", None) is not None:
            self.start_sampler.observe(out["f"])
        f = out["f"] + 1
        clip = m.clip_id[f]
        hand = self.labels.active[f, 4:6]
        real = out["support"][:, 4:6] > 1.
        self.diag.add_(torch.stack((hand.sum(), real.sum(), (hand & real).sum())))
        if self.phase is not None:
            # Exactly one adjustment per completed episode. A fall after the
            # milestone does not undo an earlier successful crossing.
            scored = self.focus & out["done"] & m.clip_has_terrain[clip]
            passed = f - out["term"].long() >= self.milestone[clip]
            change = torch.where(passed, -.05, .05)
            self.phase.copy_(torch.where(scored, (self.phase + change).clamp(0, .99), self.phase))
            self.stats.add_(torch.stack(((scored & passed).sum(), scored.sum())))
            return
        lo, hi = self.interval(clip)
        success = (f == hi) & ~out["term"] & ((m.root_p[f] - out["s1"][:, :3]).norm(dim=-1) < .30)
        scored = m.clip_has_terrain[clip] & (f >= lo) & (f <= hi) & ((f == hi) | out["term"])
        # Score only the curriculum lanes, excluding harder uniform resets.
        scored = scored & (torch.arange(len(f), device=f.device) % 2 == 0)
        self.stats.add_(torch.stack(((scored & success).sum(), scored.sum())))
        advance = self.stats[1] >= 1024
        rate = self.stats[0] / self.stats[1].clamp_min(1)
        self.progress.copy_(torch.where(advance & (rate >= .99), (self.progress - .05).clamp_min(0), self.progress))
        self.stats.mul_((~advance).float())

    def actor_inputs(self, history, state, f):
        return (history, state, self.m.terrain_boxes[self.m.clip_id[f], :self.labels.box_count],
                *self.labels.targets(f), reference_command(self.m, state, f))

    def act(self, pi, history, state, f):
        return pi(*self.actor_inputs(history, state, f))

    def reward(self, S, f, a, prev, prediction=None, measured=None):
        m, labels = self.m, self.labels
        p, r, v, w, q, qd = S
        rp, rr, rv, rw, rq, rqd = m.ref_state(f)
        def mse(x):
            return x.square().mean(-1)
        pose = torch.exp(-(p-rp).square().sum(-1)/.25**2 - rot_angle_sq(r, rr)/.5**2)
        speed = torch.exp(-mse(v-rv)/.6**2 - mse(w-rw)/2.**2)
        joints = torch.exp(-mse(q-rq)/.32**2)
        rates = torch.exp(-mse(qd-rqd)/3.**2)
        geom = labels.sites(S, m.terrain_boxes[m.clip_id[f], :labels.box_count])
        contact = contact_terms(geom, labels.xyz[f], labels.active[f], p, r, rp, rr, prediction, measured)
        lim = ((q-self.mdp.soft_hi).relu() + (self.mdp.soft_lo-q).relu()).sum(-1)
        reg = .10*(a-prev).square().sum(-1) + 2*lim
        # Match the framework's 0.1 maximum per step and 10.0 value clip.
        return (3*pose + speed + 2.5*joints + .5*rates + contact - reg) * (.1/15)
