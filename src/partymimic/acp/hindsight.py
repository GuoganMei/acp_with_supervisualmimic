"""Successful physical episodes only. No reference labels enter the planner optimizer."""
import numpy as np
import torch

from .planner import INPUT
from .labels import WINDOW, MIN_HOLD

STEPS = 500
DRAIN = 24
RING = STEPS + DRAIN
LABEL = 9 * 4


def qualify_reference(start, end, duration):
    return (10 * start <= duration) & (10 * end >= 9 * duration)


def qualify_goal(distance, dz):
    return (distance < .5) & (dz.abs() < .1)


def label_contacts(pose, xyz, load, lengths, previous):
    """Row t holds the pre-action yaw pose and the force measured at t+1.

    The first possible new onset is one tick after the observation. A support
    spanning the start of a recorded window must not generate a false onset.
    """
    n, steps, bodies = load.shape
    t = torch.arange(steps, device=load.device)[None, :, None]
    active = (load > 1.) & (t < lengths[:, None, None])
    onset = active & ~torch.cat((previous[:, None], active[:, :-1]), 1)
    # Run length from each t. Filter before the reverse search, including the last segment.
    off = torch.where(~active, t, steps).flip(1).cummin(1).values.flip(1)
    onset = onset & (off - t >= MIN_HOLD)
    index = torch.where(onset, t, steps).flip(1).cummin(1).values.flip(1)
    target = xyz.gather(1, index.clamp_max(steps - 1)[..., None].expand(n, steps, bodies, 3))
    dx, dy, dz = (target - pose[:, :, None, :3]).unbind(-1)
    c, s = pose[..., 3:4], pose[..., 4:5]
    x, y = dx*c + dy*s, dy*c - dx*s
    valid = (index < steps) & (index - t < WINDOW) & (x.abs() <= .8) & (y.abs() <= .5)
    points = torch.stack((x, y, dz), -1)
    return torch.where(valid[..., None], points, 0.), valid


class Recorder:
    """500 samples per episode. A drain margin protects a just-finished episode at reset."""
    def __init__(self, n, device, *, input_dim=INPUT):
        self.env = torch.arange(n, device=device)
        self.raw = torch.empty(n, RING + 1, input_dim, device=device, dtype=torch.float16)
        self.geom = torch.empty(n, RING + 1, 5 + LABEL, device=device)
        self.head = torch.zeros_like(self.env)
        self.offset = torch.zeros_like(self.env)
        self.pending = torch.zeros(n, 6, device=device)
        self.previous = torch.zeros(n, 9, dtype=torch.bool, device=device)
        self.leading = torch.zeros_like(self.previous)
        self.before = torch.zeros_like(self.previous)
        self.t = torch.arange(STEPS, device=device)

    def reset(self, mask, remaining, is_goal):
        # T3 clips can exceed 500 ticks. Sample a contiguous section rather
        # than systematically discarding all descents and later flat commands.
        span = (remaining - STEPS).clamp_min(0)
        shift = (torch.rand_like(span, dtype=torch.float32) * (span + 1)).long()
        self.offset.copy_(torch.where(mask, torch.where(is_goal, 0, shift), self.offset))
        self.previous.masked_fill_(mask[:, None], False)

    def record(self, tick, features, position, yaw, cop, load, done, admit, tile, quality, cutoff):
        i = tick - self.offset
        row = torch.where((i >= 0) & (i < STEPS), (self.head + i) % RING, RING)
        self.raw[self.env, row] = features.half()
        self.geom[self.env, row] = torch.cat((position, yaw, cop.flatten(1), load), -1)
        self.leading.copy_(torch.where((i == 0)[:, None], self.previous, self.leading))
        self.previous.copy_(load > 1.)
        # Reaching the goal defines the end of the demonstration, even when
        # the simulator runs longer to check standing. Censor only a window
        # that missed the end because the recorder ran out of space.
        segment = torch.minimum(i + 1, cutoff - self.offset)
        length = segment.clamp(0, STEPS)
        usable = torch.where(segment > STEPS, length - (WINDOW + MIN_HOLD - 1), length)
        accepted = done & admit & (usable >= MIN_HOLD) & quality.isfinite()
        meta = torch.stack((self.head, length, usable, tile, quality, tick), -1)
        self.pending.copy_(torch.where(accepted[:, None], meta, self.pending))
        self.before.copy_(torch.where(accepted[:, None], self.leading, self.before))
        self.head.copy_(torch.where(done, (self.head + (i+1).clamp(0, STEPS)) % RING, self.head))

    def flush(self, replay):
        envs = torch.where(self.pending[:, 2] > 0)[0]
        for ids in envs.split(128):
            if not ids.numel():
                continue
            meta = self.pending[ids]
            rows = (meta[:, :1].long() + self.t) % RING
            pose, xyz, load = self.geom[ids[:, None], rows].split((5, 27, 9), -1)
            target, valid = label_contacts(pose, xyz.unflatten(-1, (9, 3)), load,
                                           meta[:, 1].long(), self.before[ids])
            sample = torch.cat((self.raw[ids[:, None], rows], target.flatten(-2).half(), valid.half()), -1)
            # The unwritten suffix can hold arbitrary values. Only the recorded
            # prefix participates in finite checks or replay sampling.
            sample.masked_fill_((self.t[None] >= meta[:, 2:3])[:, :, None], 0.)
            finite = torch.isfinite(sample).all((1, 2))
            replay.add(sample, meta[:, 2:5], finite)
        self.pending.zero_()


class SuccessfulReplay:
    """Reference FIFO per kind, or goal episodes ranked by work/distance in each tile."""
    def __init__(self, device, *, stage, seed, per_kind=160, per_tile=12, kinds=3, input_dim=INPUT):
        self.input_dim = input_dim
        self.device = device
        self.random = np.random.default_rng(seed)
        if kinds not in (3, 4):
            raise ValueError("Expected three or four reference pools")
        self.kinds = kinds
        self.capacity = [per_kind] * kinds + ([per_tile] * 30 if stage == 3 else [])
        self.starts = np.cumsum([0] + self.capacity[:-1])
        self.length = np.zeros(sum(self.capacity), dtype=np.int64)
        self.quality = np.full(len(self.length), np.inf)
        self.write = np.zeros(len(self.capacity), dtype=np.int64)
        self.accepted = np.zeros(len(self.capacity), dtype=np.int64)
        self.samples = torch.empty(len(self.length), STEPS, input_dim + LABEL, dtype=torch.float16, device=device)

    def __len__(self):
        return int(self.length.sum())

    def add(self, sample, meta, finite):
        chosen = {}
        for i, (length, tile, quality, ok) in enumerate(torch.cat((meta, finite[:, None]), -1).cpu().tolist()):
            if not ok:
                continue
            tile = int(tile)
            self.accepted[tile] += 1
            start, size = self.starts[tile], self.capacity[tile]
            if tile < self.kinds:
                slot = start + self.write[tile] % size
                self.write[tile] += 1
            else:
                slot = start + self.quality[start:start+size].argmax()
                if quality >= self.quality[slot]:
                    continue
            self.quality[slot] = quality
            self.length[slot] = int(length)
            chosen[slot] = i
        if chosen:
            dst = torch.tensor(list(chosen), device=self.device)
            src = torch.tensor(list(chosen.values()), device=self.device)
            self.samples.index_copy_(0, dst, sample.index_select(0, src))

    def indices(self, n):
        """Partition by count, then uniform kind, uniform occupied tile, uniform stored tick."""
        counts = np.add.reduceat(self.length, self.starts)
        if not counts.sum():
            raise ValueError("No successful planner episodes")
        rng = self.random
        goal = rng.random(n) * counts.sum() >= counts[:self.kinds].sum()
        tile = np.empty(n, dtype=np.int64)
        if (~goal).any():
            tile[~goal] = rng.choice(np.flatnonzero(counts[:self.kinds]), size=(~goal).sum())
        if goal.any():
            groups = counts[self.kinds:].reshape(3, 10)
            kinds = rng.choice(np.flatnonzero(groups.sum(1)), size=goal.sum())
            selected = np.empty_like(kinds)
            for k in np.unique(kinds):
                selected[kinds == k] = self.kinds + k * 10 + rng.choice(np.flatnonzero(groups[k]), size=(kinds == k).sum())
            tile[goal] = selected
        ends = self.length.cumsum()
        base = np.cumsum(counts) - counts
        draw = base[tile] + (rng.random(n) * counts[tile]).astype(np.int64)
        slot = np.searchsorted(ends, draw, side="right")
        return slot * STEPS + draw - (ends[slot] - self.length[slot])

    def sample(self, n):
        index = torch.as_tensor(self.indices(n), device=self.device)
        sample = self.samples.flatten(0, 1).index_select(0, index).float()
        features, points, valid = sample.split((self.input_dim, 27, 9), -1)
        return features, points.unflatten(-1, (9, 3)), valid.bool()
