"""ACP planning attached to PartyMimic collection, replay and BPTT. Isolated from Stage 1."""
from copy import deepcopy

import torch
from torch import nn

from .. import terrain
from ..mdp import unflatten_state
from ..networks import Critic
from ..optim import FlatAdam
from ..rotations import yaw_mat
from .goals import Goals, MAX_STAIRS, ROUTE_DIM, TIMEOUT, goal_command, goal_failure
from .hindsight import DRAIN, Recorder, SuccessfulReplay, qualify_reference
from .measure import MeasuredContacts
from .commands import encode_xy, reference_command, width
from .planner import HISTORY, CELLS, ContactActor, Planner, choose_plan, reference_plan, reference_targets, schedules
from .post_reward import PostReward, command_error, style_labels
from .stage1 import Stage1
from . import variants, h_study


def flat_teacher_loss(student, teacher, flat):
    """Distill on real replay states only. Selection uses clip identity even after shuffling."""
    weight = flat.detach().float()
    err = nn.functional.smooth_l1_loss(student, teacher.detach(), beta=.5, reduction="none").mean(-1)
    squared = (student.detach() - teacher.detach()).square().mean(-1)
    total = (err * weight).sum()
    count = weight.sum()
    stats = torch.stack((total.detach(), (squared * weight).sum(), count))
    return total / count.clamp_min(1), stats


def world_plan(state, plan):
    xyz = state[0][:, None] + plan @ yaw_mat(state[1]).transpose(-1, -2)
    return torch.cat((xyz, plan.ne(0).any(-1, keepdim=True)), -1).detach()


def clip_goal_value(value, limit):
    return value.clamp(-limit, limit) if limit > 0 else value


def goal_value_guard(loss, grad_norm, mean, multiplier):
    """Decide the current update on the previous mean, then track finite changes in scale.

    Promoting many goal lanes at once can change the loss distribution. An
    accepted-only mean can lock out all later updates. A rejected finite batch
    contributes at most the old threshold to the EMA, never a gradient.
    """
    finite = torch.isfinite(grad_norm) & torch.isfinite(loss)
    accept = finite
    sample = loss
    if multiplier > 0:
        limit = multiplier * mean.clamp_min(torch.finfo(mean.dtype).eps)
        accept = finite & ((mean <= 0) | (loss < limit))
        sample = torch.minimum(loss, limit)
    next_mean = torch.where(mean > 0, .99 * mean + .01 * sample, loss)
    return accept, torch.where(finite, next_mean, mean)


def load_world(model, source, extend):
    weights = dict(source)
    if extend:
        # Stage 3 adds two predicted binary style events per link. Retain dynamics,
        # support logits and load predictions from Stage 2, in that order.
        last = f"net.{len(model.net)-1}."
        for name in ("weight", "bias"):
            before = source[last+name]
            after = torch.zeros_like(model.state_dict()[last+name])
            if len(after) != len(before) + 18:
                raise ValueError("Expected nine pairs of new style outputs")
            after[:-18].copy_(before)
            if name == "bias":
                after[-18:-9] = -5.
            weights[last+name] = after
    model.load_state_dict(weights, strict=True)


class ReferenceReplay:
    """Stage 2 frame pairs. Stage into a fixed tensor inside the CUDA graph;
    advance the ring only after a real collection tick, outside capture.
    """
    def __init__(self, rows, input_dim, device, seed, kinds):
        self.pending = torch.empty(rows, input_dim + 36, device=device)
        self.data = self.pending.new_empty((DRAIN, *self.pending.shape))
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.ticks = 0
        self.accepted = torch.zeros(kinds, dtype=torch.long)  # no hindsight episodes

    @torch.no_grad()
    def record(self, features, state, labels, frames, mixed, aligned_motion=None):
        if aligned_motion is not None:
            points, valid = h_study.local_targets(aligned_motion, labels, state, frames)
        else:
            points, valid = reference_targets(state, *labels.targets(frames))
        rows = torch.cat((features, points.flatten(1), valid.float()), -1)
        self.pending.copy_(variants.contact_rows(rows) if mixed else rows)

    def commit(self):
        self.data[self.ticks % DRAIN].copy_(self.pending)
        self.ticks += 1

    def __len__(self):
        return min(self.ticks, DRAIN) * len(self.pending)

    def sample(self, n):
        ids = torch.randint(len(self), (n,), generator=self.rng, device=self.data.device)
        rows = self.data.flatten(0, 1).index_select(0, ids)
        return rows[:, :-36], rows[:, -36:-9].reshape(n, 9, 3), rows[:, -9:].bool()


class FlatReferenceReplay(SuccessfulReplay):
    """Flat reference frames and measured obstacle episodes, uniform by available kind."""
    def __init__(self, device, *, flat_envs, mixed, **kwargs):
        super().__init__(device, **kwargs)
        self.flat_envs = flat_envs
        self.flat = ReferenceReplay(flat_envs * 3 // 4 if mixed else flat_envs,
                                    self.input_dim, device, kwargs["seed"], self.kinds)
        self.flat_draws = self.terrain_draws = 0

    def record_flat(self, features, state, labels, frames, mixed):
        n = self.flat_envs
        self.flat.record(features[:n], tuple(v[:n] for v in state[:2]), labels, frames[:n], mixed)

    def add(self, sample, meta, finite):
        super().add(sample, meta, finite & (meta[:, 1] > 0))

    def sample(self, n):
        kinds = int((self.accepted[1:] > 0).sum())
        count = max(1, round(n / (1 + kinds)))
        flat = self.flat.sample(count)
        self.flat_draws += count
        self.terrain_draws += n - count
        if count == n:
            return flat
        terrain_batch = super().sample(n - count)
        idx = torch.randperm(n, device=self.device, generator=self.flat.rng)
        return tuple(torch.cat(pair).index_select(0, idx) for pair in zip(flat, terrain_batch))


class PostTask(Stage1):
    supervision = "hindsight"  # legacy tasks constructed without CLI options
    building_stage1 = False
    xy_goal = False

    def __init__(self, robot, mdp, args, layout):
        mode = getattr(args, "acp_command", "velocity")
        self.xy_goal = mode == "goal_xy"
        dim = width(mode)
        self.command_slice = slice(HISTORY, HISTORY + dim)
        self.forward_view = getattr(args, "acp_forward_view", False)
        super().__init__(robot, mdp, args.horizon, post_envs=args.num_envs if args.acp_stage == 2 or self.xy_goal else 0,
                         obstacle_only=getattr(args, "acp_obstacle_only", False))
        kinds = 4 if self.sit else 3
        if not len(self.stairs):
            raise ValueError("Post-training requires all three terrain pools")
        self.args = args
        self.dev = dev = self.m.q.device
        self.stage = args.acp_stage
        self.goals = Goals(args.num_envs, dev, xy_goal=self.xy_goal, kinds=kinds) if self.stage == 3 else None
        # The procedural top landing must remain visible when a local
        # reference subset contains only shorter flights of stairs.
        self.scan_boxes = max(self.labels.box_count, MAX_STAIRS if self.goals is not None else 0)
        self.variant = getattr(args, "acp_stage2_variant", None)
        self.flat_no_contact = getattr(args, "acp_flat_no_contact", False)
        if self.flat_no_contact:
            self.labels.disable_flat_plan(self.m)
            print("ACP G10 Stage 2: flat planner targets empty, tracker plan zero, contact rewards disabled", flush=True)
        self.study = study = getattr(args, "acp_h_study", None)
        self.rebase = study in h_study.ALIGNED
        self.planner_only = study in h_study.PLANNER_ONLY
        self.guidance = None
        self.unlock = torch.zeros((), dtype=torch.bool, device=dev) if study == "H7" else None
        self.start_sampler = (h_study.StartSampler(self.m, args.num_envs, args.motion_dir, study)
                              if study in h_study.START_BANK else None)
        self.mixed = self.variant == "mixed" or study == "H5"
        self.aligned = self.mixed or self.variant == "teacher"
        self.actor = (variants.AlignedActor(mixed=self.mixed, command_dim=dim, freeze_reference=study == "H5")
                      if self.aligned else
                      ContactActor(dim, latent_dim=getattr(args, "acp_latent_dim", 32),
                                   forward_view=self.forward_view)).to(dev)
        self.flat_teacher_weight = getattr(args, "acp_flat_teacher_weight", 0.)
        self.flat_teacher = None
        if self.flat_teacher_weight:
            self.teacher_stats = self.m.q.new_zeros(3)
        if self.planner_only:
            self.actor.requires_grad_(False)
        if self.variant == "freeze_decoder" or study == "H7":
            self.actor.dec.requires_grad_(False)
        self.planner = Planner(dim, forward_view=self.forward_view).to(dev, memory_format=torch.channels_last)
        input_dim = HISTORY + dim + self.planner.xy.shape[0]
        self.planner_opt = torch.optim.Adam(self.planner.parameters(), lr=1e-4, fused=True, capturable=True)
        self.eta_obs, self.eta_rew, self.goal_weight = (self.m.q.new_zeros(()) for _ in range(3))
        self.progress.zero_()
        self.plan_world = self.m.q.new_zeros(args.num_envs, 9, 4)
        self.paper = (variants.MixedReward if self.mixed else PostReward)(self, robot, layout)
        if self.aligned:
            self.branch_stats = self.m.q.new_zeros(9)
            self.branch_steps = self.m.q.new_zeros(kinds, 2, dtype=torch.long)
            ids = torch.arange(args.num_envs, device=dev)
            self.reference = variants.reference_lanes(ids) if self.mixed else torch.zeros_like(ids, dtype=torch.bool)
        self.real_stats = self.m.q.new_zeros(kinds, 4)
        self.plan_stats = self.m.q.new_zeros(4)
        self.target_stats = self.m.q.new_zeros(9)
        self.output_stats = self.m.q.new_zeros(9)
        self.observations = self.m.q.new_zeros(())
        self.cmd_stats = self.m.q.new_zeros(2)
        self.slice = layout.slices["terrain"]
        self.normalize = layout.normalize
        if self.goals is not None:
            self.frame0 = self.m.clip_start[self.flat[self.m.clip_len[self.flat].argmax()]]
        if self.goals is not None and int(self.m.clip_len[self.flat].max()) <= TIMEOUT:
            raise ValueError("The scratch interval for a procedural rollout must cover the 750-tick episode")
        self.supervision = getattr(args, "acp_planner_supervision", "reference" if self.stage == 2 else "hindsight")
        self.building_stage1 = self.supervision == "stage1_rollout"
        if self.supervision == "reference":
            rows = args.num_envs * 3 // 4 if self.mixed else args.num_envs
            self.replay = ReferenceReplay(rows, input_dim, dev, args.seed, kinds)
            self.recorder = None
        else:
            replay_args = dict(stage=self.stage, seed=args.seed, kinds=kinds, input_dim=input_dim,
                               per_kind=args.acp_replay_episodes, per_tile=args.acp_tile_episodes)
            if self.supervision == "flat_reference":
                self.replay = FlatReferenceReplay(dev, flat_envs=args.num_envs // 2, mixed=self.mixed, **replay_args)
            else:
                self.replay = SuccessfulReplay(dev, **replay_args)
            self.recorder = Recorder(args.num_envs, dev, input_dim=input_dim)
        self.goal_critic = None
        self.goal_loss = self.m.q.new_zeros(())
        self.goal_skip = self.m.q.new_zeros(())
        self.goal_ema = self.m.q.new_zeros(())
        self.goal_sat = self.m.q.new_zeros(())
        if self.goals is not None:
            self.goal_critic = Critic(87 + 3 + 187 + dim + 3 + 27).to(dev)
            self.goal_opt = FlatAdam(self.goal_critic.parameters(), .001)
        self.planner_updates = 0
        self.planner_credit = 0
        self.tick = 0
        if study:
            self.study_steps = torch.zeros(6, device=dev)
            print(f"ACP {study}: rebase={self.rebase}, planner_only={self.planner_only}, "
                  f"mixed={self.mixed}, flat_hybrid={study in h_study.FLAT_HYBRID}", flush=True)
        self.schedule(0)

    def schedule(self, it):
        args = self.args
        if self.stage == 2:
            obs, rew = schedules(it, args.acp_obs_start, args.acp_rew_start, args.acp_anneal)
            if obs > 0 and not self.planner_updates:
                raise RuntimeError("Contact handover would use an untrained planner. Inspect successful episodes.")
        else:
            obs, rew = 1., 1.
        if getattr(self, "unlock", None) is not None:
            self.unlock.fill_(it >= args.acp_h_unlock)
        self.eta_obs.fill_(obs)
        self.eta_rew.fill_(rew)
        self.progress.copy_(self.eta_obs)
        self.goal_weight.fill_(float(it >= args.acp_goal_warmup))

    def initialize(self, ck, wm, critic):
        if getattr(self, "flat_no_contact", False) and not ck["args"].get("acp_flat_no_contact"):
            raise ValueError("G10 requires a flat-no-contact parent")
        if ck["args"].get("acp_latent_dim", 32) != getattr(getattr(self, "args", None), "acp_latent_dim", 32):
            raise ValueError("Parent ACP latent width mismatch")
        if width(ck["args"].get("acp_command", "velocity")) != (2 if self.xy_goal else 3):
            raise ValueError("Parent ACP command mode mismatch")
        if self.xy_goal and ck["args"].get("acp_terrain_goal", "lookahead") != getattr(
                self.args, "acp_terrain_goal", "lookahead"):
            raise ValueError("Parent ACP terrain goal mismatch")
        parent = ck["args"].get("acp_stage", 1)
        if parent > 1 and ck["args"].get("acp_forward_view", False) != getattr(self, "forward_view", False):
            raise ValueError("Parent planner field of view mismatch")
        if self.building_stage1 and (parent != 1 or self.stage != 2):
            raise ValueError("stage1_rollout requires a Stage 1 parent and Stage 2 training")
        if parent not in (self.stage-1, self.stage):
            raise ValueError(f"Cannot initialize Stage {self.stage} from Stage {parent}")
        if getattr(self, "variant", None) and parent != 1:
            raise ValueError("Stage 2 comparisons must start from L")
        early = getattr(getattr(self, "args", None), "acp_stage3_early_parent", None)
        if self.stage == 3 and (parent == 2 or early is not None):
            from .options import validate_stage3_handover
            handover = validate_stage3_handover(ck, early)
            if early is not None:
                print(f"ACP Stage 3 early parent {early}: obs={handover['eta_obs']:.4f}, "
                      f"reward={handover['eta_rew']:.4f}, planner updates={handover['updates']}", flush=True)
        if parent == 1:
            self.actor.from_stage1(ck)
            if getattr(self, "flat_teacher_weight", 0.):
                # Copy after strict S1 transfer. No RNG consumption or shared storage.
                self.flat_teacher = deepcopy(self.actor).requires_grad_(False).eval()
        else:
            self.actor.load_state_dict(ck["pi"], strict=True)
            self.planner.load_state_dict(ck["planner"], strict=True)
            if parent == self.stage:
                self.planner_updates = ck["acp_state"]["updates"]
                if self.goals is not None:
                    self.goal_critic.load_state_dict(ck["goal_critic"])
        load_world(wm, ck["wm"], extend=parent == 2 and self.stage == 3)
        weights = variants.extend_critic(ck["critic"]) if self.mixed else ck["critic"]
        critic.load_state_dict(weights, strict=True)
        for mod in (wm, self.actor, self.planner, critic, self.goal_critic):
            if mod is not None and not all(torch.isfinite(t).all() for t in mod.state_dict().values()):
                raise ValueError("Nonfinite parent weights")
        print(f"ACP {parent} -> {self.stage}: strict {self.variant or 'contact-only'} transfer from {ck['iteration']}, "
              "WM and reference critic loaded, new learner optimizers", flush=True)

    def checkpoint(self, full=False):
        to_cpu = lambda module: {k: v.detach().to("cpu", copy=True) for k, v in module.state_dict().items()}
        state = {"planner": to_cpu(self.planner),
                 "acp_state": {"eta_obs": float(self.eta_obs), "eta_rew": float(self.eta_rew),
                               "updates": self.planner_updates, "accepted": self.replay.accepted.tolist()}}
        if full:
            state["planner_opt"] = self.planner_opt.state_dict()
            if self.goals is not None:
                state.update(goal_critic=self.goal_critic.state_dict(), goal_opt=self.goal_opt.state_dict(),
                             goal_level=self.goals.level, goal_ema=self.goals.ema)
        return state

    def frames(self, env_ids, group):
        m = self.m
        def draw(pool):
            return pool[torch.randint(len(pool), env_ids.shape, device=self.dev)]
        if getattr(self, "sit", ()):
            # Same fixed assignment as the four-task Stage 1, with Stage 2 random starts.
            task = ((env_ids - self.obstacle_start) // 4) % 3
            obstacle = torch.where(task == 2, self.sit[0], torch.where(task == 1, draw(self.stairs), draw(self.box)))
        else:
            obstacle = torch.where(env_ids % 8 < 4, draw(self.box), draw(self.stairs))
        clip = obstacle if getattr(self, "obstacle_only", False) else torch.where(group.bool(), obstacle, draw(self.flat))
        start = m.clip_start[clip]
        if self.building_stage1:
            return start, m.frame_bin[start]
        if self.stage == 2:
            start = start + (torch.rand_like(start, dtype=torch.float32) * .98 * (m.clip_len[clip] - 1)).long()
            if getattr(self, "start_sampler", None) is not None:
                start = torch.where(group.bool(), start, self.start_sampler.sample(env_ids))
        else:
            # A valid scratch index keeps generic vectorized buffer kernels in bounds.
            # The pose, geometry, command, termination, reward and value are all replaced.
            start = torch.where(self.goals.is_goal[env_ids], self.frame0, start)
        return start, m.frame_bin[start]

    def bind(self, env, buffer):
        if self.supervision == "flat_reference":
            flat = env.reset_pools.env_group == 0
            if not torch.equal(flat, env.all_env_ids < self.replay.flat_envs):
                raise ValueError("flat_reference requires the standard flat / terrain split")
        if self.mixed:
            self.sensor = env.support = variants.MixedContacts(env.sim, env.N, env.device)
            buffer.fields["acp_reference"] = ((), torch.bool)
            buffer.data["acp_reference"] = torch.zeros(buffer.T, buffer.N, dtype=torch.bool, device=self.dev)
            print("Stage 2 physical reference/contact lanes", env.N//4, 3*env.N//4, flush=True)
        elif self.study in h_study.FLAT_HYBRID:
            self.sensor = env.support = variants.MixedContacts(env.sim, env.N, env.device)
        else:
            self.sensor = env.support = MeasuredContacts(env.sim, env.N, env.device,
                                                         motor=env if self.goals is not None else None)
        self.buffer = buffer
        self.goal_mask = torch.zeros_like(env.f, dtype=torch.bool) if self.goals is None else self.goals.is_goal
        if self.goals is not None:
            buffer.fields["route"] = (ROUTE_DIM, torch.float32)
            buffer.data["route"] = torch.zeros(buffer.T, buffer.N, ROUTE_DIM, device=self.dev)
        self.reset(env, torch.ones_like(self.goal_mask))
        print("ACP post-training physical lanes (reference, procedural)",
              int((~self.goal_mask).sum()), int(self.goal_mask.sum()), flush=True)

    def reset(self, env, done):
        if self.goals is not None:
            self.goals.reset(env, done)
        self.sensor.duration.masked_fill_(done[:, None], 0.)
        remaining = self.m.clip_end[self.m.clip_id[env.f]] - env.f
        if self.recorder is not None:
            self.recorder.reset(done, remaining, self.goal_mask)

    def boxes(self, xi):
        return xi[:, self.slice].unflatten(-1, (terrain.BOXES, 7))[:, :self.scan_boxes]

    def policy(self, history, state, xi, f, route, goal, alignments=None):
        if not self.mixed:
            return self.action(history, state, xi, f, route, goal, alignments)
        # The physical and replay layouts both repeat [L, contact, contact, contact].
        contact = variants.contact_rows
        ref = self.actor.reference_action(self.m, history[::4], tuple(x[::4] for x in state), f[::4])
        # Generate the same number of handover draws per step as the baseline.
        draw = contact(torch.rand_like(f, dtype=torch.float32))
        act, target, features, plan = self.action(
            contact(history), tuple(contact(x) for x in state), contact(xi), contact(f), None, None, alignments, draw)
        return (variants.interleave(ref, act), variants.contact_only(target),
                variants.contact_only(features), variants.contact_only(plan))

    def action(self, history, state, xi, f, route, goal, alignments=None, draw=None):
        cmd = reference_command(self.m, state, f)
        if route is not None:
            auto = encode_xy(state, route[:, :2], .5) if self.xy_goal else goal_command(state, route)
            cmd = torch.where(goal[:, None], auto, cmd)
        obs, heights, features = self.actor.sense(history, state, self.boxes(xi), cmd)
        # Planner supervision is independent of the handover. Hard top-1 and
        # occupancy are frozen for a tracker update, as in the ACP pipeline.
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=features.is_cuda):
            predicted = self.planner.plan(features.detach())
        if self.stage == 2:
            if getattr(self, "rebase", False):
                oracle, _ = h_study.local_targets(self.m, self.labels, state, f)
            else:
                oracle = reference_plan(state, *self.labels.targets(f))
            if draw is None:
                draw = torch.rand_like(f, dtype=torch.float32)
            plan = choose_plan(predicted, oracle, self.eta_obs, draw)
            if getattr(self, "flat_no_contact", False):
                # Apply only to the tracker. Keep the raw prediction for diagnostics.
                terrain = self.m.clip_has_terrain[self.m.clip_id[f]]
                plan = torch.where(terrain[:, None, None], plan, 0.)
        else:
            plan = predicted
        packed = self.actor.pack(obs, heights, plan, cmd)
        if alignments is not None:
            alignments.append(self.actor.alignment(self.m, f, state, packed))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=features.is_cuda):
            action = self.actor(packed).float()
        return action, world_plan(state, predicted), features, plan

    def collect(self, env, history):
        state = env.state()
        route = self.goals.route if self.goals is not None else None
        act, target, self.features, plan = self.policy(history, state, env.xi, env.f, route, self.goal_mask)
        if self.supervision == "reference":
            self.replay.record(self.features, state, self.labels, env.f, self.mixed,
                               self.m if self.rebase else None)
        elif self.supervision == "flat_reference":
            self.replay.record_flat(self.features, state, self.labels, env.f, self.mixed)
        if self.study:
            # Occupancy is a diagnostic of the hard deployed planner, independent of handover.
            flat = ~self.m.clip_has_terrain[self.m.clip_id[env.f]]
            if self.mixed:
                flat = flat & ~self.reference
            moving = flat & (self.m.root_v[env.f,:2].square().sum(-1) > .2**2)
            foot = target[:, :2, 3].bool().any(-1)
            label = self.replay.pending[:, -9:-7].bool().any(-1)
            if self.mixed:
                label = variants.contact_only(label)
            self.study_steps.add_(torch.stack((flat.sum(), (flat & foot).sum(), moving.sum(),
                                               (moving & foot).sum(), (moving & label).sum(),
                                               (flat & ~target[:,:,3].bool().any(-1)).sum())))
        if self.start_sampler is not None:
            self.start_sampler.observe(env.f)
        self.plan_world.copy_(target)
        self.output_stats.add_(target[..., 3].sum(0))
        self.observations.add_(len(target) * 3 // 4 if self.mixed else len(target))
        self.pose = state[0], yaw_mat(state[1])[:, :2, 0]
        return act

    def episode_end(self, state, xi, step, term, timeout, bad):
        if self.goals is None:
            if getattr(self, "start_sampler", None) is not None:
                timeout = timeout | self.start_sampler.timeout(step)
            return term, timeout
        failed = goal_failure(state, self.boxes(xi), False)
        return (torch.where(self.goal_mask, failed | bad, term),
                torch.where(self.goal_mask, step >= TIMEOUT, timeout))

    def observe(self, out):
        f, t = out["f"], out["ep_step"]
        end = f + 1
        clip = self.m.clip_id[f]
        start = f - t - self.m.clip_start[clip]
        finish = end - self.m.clip_start[clip]
        admit = qualify_reference(start, finish, self.m.clip_len[clip] - 1)
        kind = (self.m.terrain_boxes[clip, :2, 2] > -9).long().sum(-1)
        if getattr(self, "sit", ()):
            kind = torch.where(clip == self.sit[0], 3, kind)
        quality = torch.zeros_like(out["r"])
        tile, cutoff = kind, t+1
        done = out["done"]
        hand = self.labels.active[end, 4:6] & ~self.goal_mask[:, None]
        real = (out["support"][:, 4:6] > 1.) & ~self.goal_mask[:, None]
        self.diag.add_(torch.stack((hand.sum(), real.sum(), (hand & real).sum())))
        ref = done & ~self.goal_mask
        if self.aligned:
            self.branch_steps.index_add_(0, kind, torch.stack((~self.reference, self.reference), -1).long())
        if self.mixed:
            out["acp_reference"] = self.reference
            admit = admit & ~self.reference
            ref = ref & ~self.reference
        metrics = torch.stack((ref, ref & ~out["term"], ref & (start == 0),
                               ref & (start == 0) & ~out["term"]), -1).float()
        self.real_stats.index_add_(0, kind, metrics)
        if self.goals is not None:
            g = self.goals
            out["route"] = g.route.clone()
            g.measure_outcome(unflatten_state(out["s1"]), self.boxes(out["xi"])[:, 0], done, out["term"])
            tile_g, work, success = g.advance(out["s1"][:, :3], self.sensor.power, t+1, done, out["term"])
            tile = torch.where(self.goal_mask, tile_g, kind)
            admit = torch.where(self.goal_mask, success, admit)
            quality = torch.where(self.goal_mask, work, quality)
            cutoff = torch.where(self.goal_mask, g.cutoff, cutoff)
        if self.supervision == "flat_reference":
            admit = admit & (kind > 0)
        if self.recorder is not None:
            self.recorder.record(t, self.features, *self.pose, self.sensor.position, out["support"],
                                 done, admit, tile, quality, cutoff)
        if self.goals is not None:
            out["support"] = torch.cat((out["support"], style_labels(self.sensor).float()), -1)

    def learn_planner(self):
        features, target, valid = self.replay.sample(self.args.acp_planner_batch)
        self.target_stats.add_(valid.float().mean(0))
        self.planner_opt.zero_grad(set_to_none=True)
        parts = self.args.acp_planner_chunks
        total = valid.sum().clamp_min(1)
        losses = []
        for x, y, m in zip(features.chunk(parts), target.chunk(parts), valid.chunk(parts)):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ce, bce = self.planner.loss(x, y, m)
            # Normalize affordance over valid targets of the entire batch, not per chunk.
            items = torch.stack((ce * (m.sum() / total), bce / parts))
            items.sum().backward()
            losses.append(items.detach())
        if getattr(self, "guidance", None) is not None:
            self.guidance.step()
        gn = nn.utils.clip_grad_norm_(self.planner.parameters(), 5.)
        ok = torch.isfinite(gn)
        self.planner_opt.found_inf = (~ok).float()
        self.planner_opt.step()
        self.planner_opt.found_inf = None
        self.planner_updates += 1
        self.plan_stats[:2].add_(torch.stack(losses).sum(0))
        self.plan_stats[2].add_(1)
        self.plan_stats[3].add_((~ok).float())

    @torch.no_grad()
    def stage1_step(self, env, history):
        # Called before the first optimizer step, with the strictly loaded parent.
        # No planner prediction, action exploration noise or model rollouts.
        state = env.state()
        cmd = reference_command(self.m, state, env.f)
        obs, heights, self.features = self.actor.sense(history, state, self.boxes(env.xi), cmd)
        oracle = reference_plan(state, *self.labels.targets(env.f))
        self.pose = state[0], yaw_mat(state[1])[:, :2, 0]
        action = self.actor(self.actor.pack(obs, heights, oracle, cmd))
        out = env.step_core(action.clamp(-20, 20))
        env.reset_masked(out["done"])
        self.reset(env, out["done"])

    @torch.no_grad()
    def build_stage1_replay(self, env, step):
        mask = torch.ones_like(env.f, dtype=torch.bool)
        env.reset_masked(mask)
        self.reset(env, mask)
        # Each environment starts at frame zero. Keep a random window of long
        # episodes, and freeze all terrain pools before any student updates.
        limit = int(self.m.clip_len.max())
        for tick in range(1, limit + 1):
            step()
            if tick % DRAIN == 0 or tick == limit:
                self.recorder.flush(self.replay)
                if tick % 600 == 0 or tick == limit:
                    print("Stage 1 physical rollout", tick, self.replay.accepted.tolist(), flush=True)
        if not self.replay.accepted.all():
            raise RuntimeError(f"Missing Stage 1 contact pool: {self.replay.accepted.tolist()}")
        self.building_stage1 = False
        self.recorder = None
        self.real_stats.zero_()
        self.diag.zero_()
        if self.aligned:
            self.branch_steps.zero_()
        env.reset_masked(mask)
        self.reset(env, mask)
        print("Frozen Stage 1 replay", len(self.replay), self.replay.accepted.tolist(), flush=True)

    def collected(self):
        self.tick += 1
        if self.supervision == "flat_reference":
            self.replay.flat.commit()
        if self.supervision == "reference":
            self.replay.commit()
        elif self.recorder is not None and self.tick % DRAIN == 0:
            self.recorder.flush(self.replay)
        if self.supervision != "hindsight" or len(self.replay) >= 1000:
            # ACP reports 10 planner steps per 24 simulator ticks. PartyMimic
            # takes 2 or 3 ticks per policy update (UTD=.4).
            self.planner_credit += self.args.acp_updates_per_24

    def update(self):
        while self.planner_credit >= 24:
            self.learn_planner()
            self.planner_credit -= 24

    def log(self, iteration):
        import json
        from pathlib import Path
        stats = self.plan_stats.tolist()
        metrics = dict(supervision=self.supervision, iteration=iteration, eta_obs=float(self.eta_obs), eta_rew=float(self.eta_rew),
                       entries=len(self.replay), accepted=self.replay.accepted.tolist(),
                       planner_updates=self.planner_updates, planner_skipped=int(stats[3]),
                       affordance=stats[0]/max(stats[2], 1), occupancy=stats[1]/max(stats[2], 1),
                       reference=self.real_stats.long().tolist(),
                       target_rate=(self.target_stats / max(stats[2], 1)).tolist() if stats[2] else None,
                       predicted_rate=(self.output_stats / self.observations.clamp_min(1)).tolist())
        if self.supervision == "flat_reference":
            metrics.update(flat_reference_entries=len(self.replay.flat), flat_reference_draws=self.replay.flat_draws,
                           terrain_hindsight_draws=self.replay.terrain_draws)
        if self.sit:
            metrics["reference_kinds"] = ["flat", "box58", "stairs_up", "sit"]
        if self.args.acp_cmd_weight:
            metrics["flat_command_error"] = float(self.cmd_stats[0] / self.cmd_stats[1].clamp_min(1))
            self.cmd_stats.zero_()
        if self.variant:
            metrics["variant"] = self.variant
        if getattr(self,"study",None):
            n, feet, moving, walking, labels, empty = self.study_steps.tolist()
            metrics.update(h_study=self.study,flat_foot_rate=feet/max(n,1),flat_empty_rate=empty/max(n,1),
                           moving_samples=int(moving),moving_foot_rate=walking/max(moving,1),
                           moving_label_rate=labels/max(moving,1),planner_only=self.planner_only)
            self.study_steps.zero_()
            if self.start_sampler is not None:
                metrics.update(self.start_sampler.log())
            if self.unlock is not None:
                metrics["encoder_unlocked"] = bool(self.unlock)
            if self.guidance is not None:
                metrics.update(self.guidance.log())
        if getattr(self, "forward_view", False):
            metrics["planner_scan_cells"] = int(self.planner.xy.shape[0])
        if getattr(self, "flat_teacher_weight", 0.):
            total, sq, count = self.teacher_stats.tolist()
            metrics.update(flat_teacher_weight=self.flat_teacher_weight, flat_teacher_samples=int(count),
                           flat_teacher_loss=total/max(count, 1), flat_teacher_rmse=(sq/max(count, 1))**.5)
            self.teacher_stats.zero_()
        if self.aligned:
            nf, no, ef, eo, copies, nr, nc, jr, jc = self.branch_stats.tolist()
            metrics.update(physical_contact_reference=self.branch_steps.tolist(),
                           latent_mse_flat=ef/max(nf, 1), latent_mse_obstacle=eo/max(no, 1),
                           latent_weight_flat=.1, latent_weight_obstacle=.1 if self.study == "H5" else .1-.08*float(self.eta_obs),
                           imagined_ref=nr, imagined_contact=nc, alignment_samples=copies,
                           reference_return=jr/nr if nr else None, contact_return=jc/max(nc, 1))
            self.branch_stats.zero_()
            self.branch_steps.zero_()
        if self.goals is not None:
            metrics.update(goal=self.goals.stats.long().tolist(), goal_loss=float(self.goal_loss),
                           goal_steps=int(self.goal_opt.n_step), goal_saturation=float(self.goal_sat),
                           goal_actor_weight=float(self.goal_weight), goal_loss_ema=float(self.goal_ema),
                           goal_outcomes=self.goals.outcomes.view(3, 10, 3).long().tolist(),
                           goal_skip=int(self.goal_skip), level_hist=torch.bincount(
                               self.goals.level[self.goal_mask], minlength=10).tolist())
            self.goals.stats.zero_()
            self.goals.outcomes.zero_()
        with (Path(self.args.log_dir) / "planner.jsonl").open("a") as stream:
            print(json.dumps(metrics, allow_nan=False), file=stream)
        print("ACP", json.dumps(metrics), flush=True)
        self.real_stats.zero_()
        self.plan_stats.zero_()
        self.target_stats.zero_()
        self.output_stats.zero_()
        self.observations.zero_()

    def starts(self, batch):
        """Stage 3 uses fixed-size, disjoint halves for the two critics, even after shuffling."""
        buffer = self.buffer
        samples, histories = [], []
        for group in (0, 1):
            ids = 2 * torch.randint(buffer.N // 2, (batch,), device=self.dev) + group
            age = buffer._randint(buffer.size_t if buffer.size_t is not None else buffer.size, batch)
            row = buffer._row(age)
            f = buffer.data["f"][row, ids]
            ok = f + self.horizon <= self.m.clip_end[self.m.clip_id[f]]
            if group:
                ok = ok & (buffer.data["ep_step"][row, ids] + self.horizon <= TIMEOUT)
            order = torch.sort((~ok).byte(), stable=True).indices
            idx = order[torch.arange(batch//2, device=self.dev) % ok.sum().clamp_min(1)]
            s, h = buffer.starts_at(age[idx], ids[idx], self.args.hist)
            s["route"] = buffer.data["route"][row[idx], ids[idx]]
            samples.append(s)
            histories.append(h)
        return tuple({k: torch.cat((a[k], b[k])) for k in a}
                     for a, b in (samples, histories))

    def goal_input(self, state, xi, prev, route, heights, plan, cmd):
        clean = self.mdp.obs(state, prev, xi, None)
        delta = route[:, :3] - state[0]
        vel = (state[2][:, None] @ yaw_mat(state[1])).squeeze(1)
        aux = torch.stack((delta[:, :2].norm(dim=-1), delta[:, 2], route[:, 6] / TIMEOUT), -1)
        return torch.cat((clean, vel, heights, cmd, aux, plan.flatten(1)), -1)

    def rollout(self, s, h, wm_transition, critic_input, value, cs):
        """PartyMimic SHAC objective, GAE data and a distinct reference-free value path."""
        from ..objective import actor_objective
        args, motion, mdp = self.args, self.m, self.mdp
        batch = len(s["f"])
        ref = batch if self.goals is None else batch//2
        horizon = self.horizon
        xi, f, prev = s["xi"], s["f"], s["a_prev"]
        xi_n = self.normalize(xi)
        state = start = unflatten_state(s["s"])
        with torch.no_grad():
            history = mdp.add_noise(mdp.obs(unflatten_state(h["s"]), h["a_prev"], h["xi"], h["f"]))
            frames = f[None, :ref] + torch.arange(horizon+1, device=self.dev)[:, None]
            goal_ref = motion.goal(frames.flatten(), args.goal_frames).view(horizon+1, ref, -1)
            if self.mixed:
                # The branch bit is privileged. Bootstrap and all GAE inputs use the same tag.
                branch = s["acp_reference"][None, :, None].expand(horizon+1, -1, -1)
                goal_ref = torch.cat((goal_ref, branch.float()), -1)
        states, acts, prevs, indices, loads, plans, routes, goal_x = [], [], [], [], [], [], [], []
        commands = []
        goal_mask = route = None
        if self.goals is not None:
            goal_mask = torch.arange(batch, device=self.dev) >= ref
            route = s["route"]
            self.goal_critic.requires_grad_(False)
        alignments = [] if self.aligned else None
        for step in range(horizon):
            act, target, features, plan = self.policy(history, state, xi, f, route, goal_mask, alignments)
            if step == 0 and self.flat_teacher is not None:
                # The first action of each rollout is evaluated on the sampled real state,
                # before the first model transition. Share the exact noisy proprioceptive
                # history and Goal XY with the student. Only the teacher always uses the
                # Stage 1 contact plan; the student keeps its ordinary handover draw.
                # Use the student's precision for the local contact transform. Only
                # the neural network runs in autocast, as in action().
                with torch.no_grad():
                    cmd = features[:, self.command_slice]
                    oracle = reference_plan(state, *self.labels.targets(f))
                    heights = features[:, self.command_slice.stop:self.command_slice.stop+CELLS]
                    obs = self.flat_teacher.obs_norm(history).flatten(1)
                    teacher_input = self.flat_teacher.pack(obs, heights, oracle, cmd)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=act.is_cuda):
                        intended = self.flat_teacher(teacher_input).float()
                    flat = ~motion.clip_has_terrain[motion.clip_id[f]]
                anchor, stats = flat_teacher_loss(act, intended, flat)
                self.teacher_stats.add_(stats)
            if args.acp_cmd_weight:
                commands.append(features[:, self.command_slice].detach())
            if self.goals is not None:
                with torch.no_grad():
                    goal_x.append(self.goal_input(tuple(x[ref:] for x in state), xi[ref:], prev[ref:], route[ref:],
                                                  features[ref:, self.command_slice.stop:self.command_slice.stop+CELLS],
                                                  plan[ref:], features[ref:, self.command_slice]))
                routes.append(route)
                route = torch.cat((route[:, :6], route[:, 6:] + 1), -1)
            state, prediction = wm_transition(state, act, prev, xi_n)
            f = f + 1
            obs = mdp.add_noise(mdp.obs(state, act, xi, f))
            history = torch.cat((history[:, 1:], obs[:, None]), 1)
            states.append(state)
            acts.append(act)
            prevs.append(prev)
            loads.append(prediction)
            indices.append(f)
            plans.append(target)
            prev = act
        def flatten(items):
            return torch.stack(items).flatten(0, 1)
        states_all = tuple(flatten(xs) for xs in zip(*states))
        prev_all = flatten(prevs)
        prev2 = torch.cat((h["a_prev"][:, -2], prev_all[:-batch]))
        r, d = self.imag_reward(states_all, flatten(indices), flatten(acts), prev_all, prev2, start,
                                xi.repeat(horizon, 1), flatten(plans), flatten(routes) if routes else None,
                                goal_mask.repeat(horizon) if routes else None, flatten(loads))
        r, d = r.view(horizon, batch), d.view(horizon, batch)
        v = value(critic_input(tuple(x[:ref] for x in state), f[:ref], xi_n[:ref], goal_ref[-1]))
        if self.goals is not None:
            final = tuple(x[ref:] for x in state)
            cmd = encode_xy(final, route[ref:, :2], .5) if self.xy_goal else goal_command(final, route[ref:])
            _, heights, features = self.actor.sense(history[ref:], final, self.boxes(xi[ref:]), cmd)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                predicted = self.planner.plan(features.detach())
            x = self.goal_input(final, xi[ref:], prev[ref:], route[ref:], heights, predicted, cmd)
            v_goal = clip_goal_value(self.goal_critic(x), args.v_clip)
            v = torch.cat((v, v_goal))
            cs["goal_data"] = (torch.stack([*goal_x, x.detach()]), r[:, ref:].detach(), d[:, ref:].detach())
        J, alive, survive = actor_objective(r, d, v, args.gamma, loop_cumprod=True)
        if args.acp_cmd_weight or self.aligned:
            flat = self.boxes(xi)[:, 0, 2] < -9.
        if args.acp_cmd_weight:
            # The mask is computed from privileged simulation geometry. Never
            # condition the actor on a terrain ID or demand walking speed mid-vault.
            eligible = flat & ~s["acp_reference"] if self.mixed else flat
            error = command_error(states_all, torch.stack(commands), alive, eligible)
            J = J - args.acp_cmd_weight * error
            self.cmd_stats.add_(torch.stack((error.detach().sum(), eligible.sum())))
        # During goal-critic warmup only reference returns can affect the actor.
        loss = variants.branch_objective(J) if self.mixed else -J[:ref].mean()
        if self.flat_teacher is not None:
            loss = loss + self.flat_teacher_weight * anchor
        if self.aligned:
            student_flat = variants.contact_rows(flat) if self.mixed else flat
            mse = torch.stack(alignments).sum(0)
            # As in L, sum over time and average over the full policy batch.
            # B's contact objective thus has its 0.75 population weight.
            weight = .1 if self.study == "H5" else variants.alignment_weight(student_flat, self.eta_obs)
            loss = loss + (mse * weight).sum() / batch
            with torch.no_grad():
                c = variants.contact_rows(J) if self.mixed else J
                jr = J[::4].sum() if self.mixed else J.new_zeros(())
                self.branch_stats.add_(torch.stack((
                    student_flat.sum() * horizon, (~student_flat).sum() * horizon,
                    (mse * student_flat).sum(), (mse * ~student_flat).sum(),
                    J.new_full((), len(c) * horizon), J.new_full((), batch - len(c)), J.new_full((), len(c)),
                    jr, c.sum())))
        if self.goals is not None:
            loss = (loss - self.goal_weight * J[ref:].mean()) / (1 + self.goal_weight)
        if not getattr(self, "planner_only", False):
            (loss / args.pi_chunks).backward()
        cs.update(S0=tuple(x[:ref] for x in start), Ss=[tuple(x[:ref].detach() for x in st) for st in states],
                  f0=s["f"][:ref], Fs=[x[:ref] for x in indices], G_all=goal_ref, xi_n=xi_n[:ref],
                  rews=r[:, :ref].detach(), dones=d[:, :ref].detach(), gc=None)
        return loss.detach(), (alive*r).detach().mean() / self.paper.step_max, survive.detach().mean()

    def fit_goal(self, data, gae):
        critic, opt, args = self.goal_critic, self.goal_opt, self.args
        critic.requires_grad_(True)
        X, r, d = data
        critic.norm.update(X)
        with torch.no_grad():
            # Match PartyMimic critic_fit() from the first update. Warmup gates only
            # the goal return in the actor. Switching target scales mid-run can
            # trip the EMA guard and reject every subsequent value update.
            raw = critic(X)
            if args.v_clip > 0:
                self.goal_sat.copy_((raw.abs() > args.v_clip).float().mean())
            if args.v_clip_raw:
                target = clip_goal_value(gae(raw, r, d), args.v_clip)
            else:
                target = gae(clip_goal_value(raw, args.v_clip), r, d)
        x, y = X[:-1].flatten(0, 1), target.flatten()
        for _ in range(args.critic_epochs):
            for idx in torch.randperm(len(x), device=self.dev).chunk(args.critic_minibatches):
                output = critic(x[idx])
                if not args.v_clip_raw:
                    output = clip_goal_value(output, args.v_clip)
                loss = (output - y[idx]).square().mean()
                opt.zero_grad()
                loss.backward()
                gn = nn.utils.clip_grad_norm_(critic.parameters(), 1.)
                val = loss.detach()
                ok, average = goal_value_guard(val, gn, self.goal_ema, args.v_guard)
                self.goal_skip.add_((~ok).float())
                self.goal_ema.copy_(average)
                opt.step(ok=ok)
        self.goal_loss.copy_(val)
