"""Optional Stage 2 comparisons. The deployed actor always has the ContactActor interface."""
import torch
from torch.nn import functional as F

from ..networks import RunningNorm, mlp, run_mlp
from .forces import Support
from .hybrid_reward import HybridReward
from .measure import MeasuredContacts
from .planner import ContactActor
from .post_reward import PostReward
from .svm_goal import svm_goal


def reference_lanes(ids):
    # Every aligned block of four belongs to exactly one terrain, even after resets.
    return ids.remainder(4) == 0


def contact_rows(x):
    """N or time-major T*N. Slot zero in each group of four is a reference rollout."""
    return x.unflatten(0, (-1, 4))[:, 1:].flatten(0, 1)


def interleave(ref, contact):
    return torch.cat((ref[:, None], contact.unflatten(0, (-1, 3))), 1).flatten(0, 1)


def contact_only(contact):
    return interleave(torch.zeros_like(contact[::3]), contact)


def branch_objective(returns):
    return -.25 * returns[::4].mean() - .75 * contact_rows(returns).mean()


def alignment_weight(flat, eta_obs):
    return torch.where(flat, .1, .1 - .08 * eta_obs)


class AlignedActor(ContactActor):
    """L's reference MLP supplies the teacher target in both B and C."""
    def __init__(self, *, mixed, command_dim=3, freeze_reference=False):
        super().__init__(command_dim)
        self.goal_norm = RunningNorm(630)
        # Its weights come from L. Do not change the random initialization of the
        # planner that the baseline constructs immediately after ContactActor.
        with torch.random.fork_rng(devices=[]):
            self.enc = mlp(630, [2048, 1024, 512, 256], 32).requires_grad_(mixed and not freeze_reference)

    def reference_z(self, motion, f, state):
        return run_mlp(self.enc, self.goal_norm(svm_goal(motion, f, state))).tanh()

    def reference_action(self, motion, history, state, f):
        z = self.reference_z(motion, f, state)
        return run_mlp(self.dec, torch.cat((z, self.obs_norm(history).flatten(1)), -1))

    def alignment(self, motion, f, state, packed):
        # The same pre-action pose and clock produced the student's contact features.
        # Stop the teacher, and stop BPTT into all earlier states via student inputs.
        with torch.no_grad():
            teacher = self.reference_z(motion, f, state)
        student = run_mlp(self.contact_encoder, packed.detach()).tanh()
        return (student - teacher).square().mean(-1)


def policy_mlps(actor):
    """Muon selects matrices by module membership, including otherwise frozen weights."""
    return [block for name in ("dec", "contact_encoder", "enc")
            if (block := getattr(actor, name, None)) is not None and block[0].weight.requires_grad]


def extend_critic(weights):
    """Warm-start the value function with a zero-weight reference indicator."""
    extended = dict(weights)
    for key in ("net.0.weight", "norm.mean", "norm.var"):
        extended[key] = F.pad(weights[key], (0, 1), value=float(key == "norm.var"))
    return extended


def export_checkpoint(ck, mixed):
    # Keep training-only modules separately for diagnostics. Unmodified Play and
    # Stage 3 load the same contact-only pi and critic shapes as the baseline.
    for key in ("pi", "pi_live"):
        if key in ck:
            weights = ck[key]
            ref = {name: weights.pop(name) for name in list(weights) if name.startswith(("enc.", "goal_norm."))}
            if key == "pi":
                ck["acp_reference"] = ref
    if mixed:
        full = ck["acp_branch_critic"] = ck["critic"]
        critic = ck["critic"] = dict(full)
        # Fold the normalized contact bit (raw value zero) into the first bias.
        offset = -full["norm.mean"][-1] / (full["norm.var"][-1] + .01**2).sqrt()
        critic["net.0.bias"] = full["net.0.bias"] + full["net.0.weight"][:, -1] * offset
        for key in ("net.0.weight", "norm.mean", "norm.var"):
            critic[key] = full[key][..., :-1].contiguous()


class MixedContacts(MeasuredContacts):
    """Preserve L's normal-filtered upward forces for its physical reward only."""
    def __init__(self, sim, n, device):
        super().__init__(sim, n, device)
        self.surface = Support(sim, n, device, peak=True, surface_only=True)

    def sample(self, substep):
        super().sample(substep)
        self.surface.sample(substep)


class MixedReward(PostReward):
    def __init__(self, stage, robot, layout):
        super().__init__(stage, robot, layout)
        self.original = self.l_mimic if self.l_mimic is not None else HybridReward(stage, label_weight=2.5)

    def compute(self, state, f, a, prev, prev2, initial, xi, world_target, route, goal,
                prediction=None, measured=None, motor=None, events=None):
        # Split before reward computation. Reference rows never use plans, eta or
        # command regularization. The shared WM predicts net support for both.
        reference = self.original.reward(
            tuple(x[::4] for x in state), f[::4], a[::4], prev[::4], prev2[::4],
            tuple(x[::4] for x in initial), xi[::4],
            prediction=prediction[::4] if prediction is not None else None,
            measured=self.task.sensor.surface.total[::4] if measured is not None else None)
        contact = super().compute(
            tuple(contact_rows(x) for x in state), contact_rows(f), contact_rows(a), contact_rows(prev),
            contact_rows(prev2), tuple(contact_rows(x) for x in initial), contact_rows(xi),
            contact_rows(world_target), None, None,
            prediction=contact_rows(prediction) if prediction is not None else None,
            measured=contact_rows(measured) if measured is not None else None,
            motor=tuple(contact_rows(x) for x in motor) if motor is not None else None)
        return interleave(reference, contact)


def mixed_starts(buffer, motion, batch, horizon, history):
    """Sample from the actual replay labels. Preserve a 1:3 split in every microbatch."""
    # Draw extra candidates per branch before discarding clips near their end.
    size = buffer.size_t if buffer.size_t is not None else buffer.size
    age = buffer._randint(size, 2 * batch)
    env = 4 * torch.randint(buffer.N // 4, (2 * batch,), device=age.device)
    env = env + torch.arange(2 * batch, device=age.device).remainder(4)
    row = buffer._row(age)
    f = buffer.data["f"][row, env]
    valid = f + horizon <= motion.clip_end[motion.clip_id[f]]
    indicator = buffer.data["acp_reference"][row, env]

    def take(mask, count):
        ok = valid & mask
        indices = torch.sort((~ok).byte(), stable=True).indices
        return indices[torch.arange(count, device=f.device) % ok.sum().clamp_min(1)]

    idx = interleave(take(indicator, batch//4), take(~indicator, 3*batch//4))
    start, hist = buffer.starts_at(age[idx], env[idx], history)
    start["acp_reference"] = indicator[idx]
    # A malformed pool must never silently turn a teacher rollout into a student.
    expected = reference_lanes(torch.arange(batch, device=f.device))
    torch._assert_async((valid[idx] & (indicator[idx] == expected)).all(), "Missing valid ACP branch in replay")
    return start, hist
