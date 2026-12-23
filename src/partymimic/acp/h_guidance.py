"""Optional model gradients for the Stage 2 contact planner, never required at inference."""

from contextlib import contextmanager

import torch

from ..mdp import unflatten_state
from .commands import reference_command
from .planner import Planner
from .post_reward import goal_progress, reference_advance


def straight_through(xyz, weights, logits, temperature=0.65):
    """Forward = deployed top-1 and binary gate. Differentiate soft XYZ and probability."""
    hard = Planner.decode(xyz, weights, logits).detach()
    # Attention already sums to one. Re-temper its log, not the probabilities themselves.
    density = (weights.float().clamp_min(1e-10).log() / temperature).softmax(-1)
    soft = (density @ xyz.float()) * logits.float().sigmoid()[..., None]
    gap = (hard - soft.detach()).square().mean()
    return hard + (soft - soft.detach()), gap


@contextmanager
def constants(*modules):
    """Freeze weights for just this BPTT path. Keep gradients through actions and states."""
    live = [p for mod in modules for p in mod.parameters() if p.requires_grad]
    try:
        for p in live:
            p.requires_grad_(False)
        yield
    finally:
        for p in live:
            p.requires_grad_(True)


def mix_gradients(params, gradients, ratio):
    """Bound guidance relative to the unmodified supervised gradient, including on bad rollouts."""
    base = torch.stack([p.grad.norm() for p in params]).norm()
    raw = torch.stack([g.norm() for g in gradients]).norm()
    good = torch.isfinite(raw) & torch.isfinite(base) & (raw > 0) & (base > 0)
    scale = torch.where(good, (ratio * base / raw.clamp_min(1e-9)).clamp_max(5.0), 0.0)
    for p, g in zip(params, gradients, strict=True):
        p.grad.add_(torch.where(good, scale * g, 0.0))
    return base, raw, scale, good


class PlannerGuidance:
    """Extra short WM rollout on real replay starts. Only the Planner sees this return."""

    def __init__(self, post, wm, sample, capture=None):
        self.post, self.wm, self.sample = post, wm, sample
        self.params = tuple(post.planner.parameters())
        self.advance = reference_advance(post.m)
        self.stats = torch.zeros(9, device=post.dev)
        self.compute = self.model_gradients if capture is None else capture(self.model_gradients, lambda: True)

    def objectives(self, s, h, params=None):
        post = self.post
        m, mdp, actor = post.m, post.mdp, post.actor
        steps = post.args.acp_h_model_horizon
        state = start = unflatten_state(s["s"])
        f, xi, prev = s["f"], s["xi"], s["a_prev"]
        batch = len(f)
        xi_n, boxes = post.normalize(xi), post.boxes(xi)
        hist = mdp.add_noise(mdp.obs(unflatten_state(h["s"]), h["a_prev"], h["xi"], h["f"]))
        states, gaps = [], []
        for _ in range(steps):
            cmd = reference_command(m, state, f)
            obs, heights, features = actor.sense(hist, state, boxes, cmd)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=features.is_cuda):
                # Treat the sensory input as a sample. State gradients still pass through
                # the closed-loop tracker and WM across the entire imagination window.
                if params is None:
                    xyz, weights, logits = post.planner(features.detach())
                else:
                    xyz, weights, logits = torch.func.functional_call(post.planner, params, (features.detach(),))
            plan, gap = straight_through(xyz, weights, logits)
            gaps.append(gap)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=features.is_cuda):
                action = actor(actor.pack(obs, heights, plan, cmd)).float()
            state, _ = self.wm.step_c(state, action, prev, xi_n)
            states.append(state)
            prev, f = action, f + 1
            frame = mdp.add_noise(mdp.obs(state, action, xi, f))
            hist = torch.cat((hist[:, 1:], frame[:, None]), dim=1)

        state = tuple(torch.stack(xs).flatten(0, 1) for xs in zip(*states))
        t = torch.arange(steps, device=f.device)
        issued = (s["f"][None] + t[:, None]).flatten()
        f = issued + 1
        ref = m.ref_state(f)
        original = post.paper.l_mimic
        terms = original.mimic_terms(state, ref, m.kin.forward(*state), tuple(x[f] for x in original.reference))
        imitation = sum(terms.values()) / 6.5
        xy = state[0][:, :2]
        before = torch.cat((start[0][:, :2], xy[:-batch]))
        progress = goal_progress(before, xy, m.goal_xy_w[issued], ref[0][:, :2], self.advance[issued])
        eligible = m.h_valid[issued]
        if post.study == "H7":
            eligible = eligible & ~m.clip_has_terrain[m.clip_id[issued]]
        progress = torch.where(eligible, progress, 0.0)
        # Only score pre-failure transitions. Do not optimize the return by ending a rollout.
        with torch.no_grad():
            ok = ((state[0][:, 2] - ref[0][:, 2]).abs() < mdp.cfg.term_height) & (
                (state[1][:, 2, 2] - ref[1][:, 2, 2]).abs() < mdp.cfg.term_tilt
            )
            survived = ok.view(steps, batch).float().cumprod(0)
            discount = post.args.gamma ** t.float()
            weight = (discount[:, None] * survived).flatten()
            weight = weight / weight.sum().clamp_min(1.0)
        return (imitation * weight).sum(), (progress * weight).sum(), torch.stack(gaps).mean().sqrt()

    @torch.enable_grad()
    def model_gradients(self):
        s, h = self.sample(self.post.args.acp_h_model_batch)
        with constants(self.post.actor, self.wm):
            # Use fresh autograd leaves sharing the current weights. Their gradient
            # accumulators must not depend on the supervised update's CUDA stream.
            leaves = {name: p.detach().requires_grad_() for name, p in self.post.planner.named_parameters()}
            imitation, progress, gap = self.objectives(s, h, leaves)
            loss = -imitation - self.post.args.acp_h_progress * progress
            grads = torch.autograd.grad(loss, tuple(leaves.values()))
        return (torch.stack((imitation.detach(), progress.detach(), gap)), *grads)

    @torch.no_grad()
    def step(self):
        values, *grads = self.compute()
        base, raw, scale, good = mix_gradients(self.params, grads, self.post.args.acp_h_ratio)
        fraction = raw * scale / base.clamp_min(1e-9)
        row = torch.cat((values, torch.stack((base, raw, scale, fraction, (~good).float(), good.float()))))
        self.stats.add_(torch.where(torch.isfinite(row), row, 0.0))

    def log(self):
        *means, skipped, updates = self.stats.tolist()
        self.stats.zero_()
        names = (
            "model_mimic",
            "model_goal",
            "hard_soft_rmse",
            "supervised_grad_norm",
            "model_grad_norm",
            "model_scale",
            "model_grad_ratio",
        )
        return dict(
            zip(names, (x / max(1, updates + skipped) for x in means)),
            model_skipped=int(skipped),
            model_updates=int(updates),
        )
