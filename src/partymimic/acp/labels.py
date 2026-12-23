"""Proxy supports inferred from kinematics, not simulated contact forces."""
import numpy as np
import torch

from .geometry import BODIES, Sites
from .geometry import scene_surface

WINDOW = 75
MIN_HOLD = 10


def events(enter, stay, surface_id):
    """Per clip. Hysteresis, minimum dwell, strictly subsequent onset or -1."""
    t = np.arange(len(enter), dtype=np.int32)[:, None]
    edge = surface_id[1:] != surface_id[:-1]
    start = np.maximum.accumulate(np.where(enter, t, -1), axis=0)
    stop = np.maximum.accumulate(np.where(stay, -1, t), axis=0)
    last_edge = np.maximum.accumulate(np.where(np.vstack((np.ones_like(enter[:1]), edge)), t, 0), axis=0)
    active = (start > stop) & (start >= last_edge)
    def bounds(a):
        on, off = a.copy(), a.copy()
        on[1:] &= ~a[:-1] | edge
        off[:-1] &= ~a[1:] | edge
        return on, off
    on, off = bounds(active)
    first = np.maximum.accumulate(np.where(on, t, -1), axis=0)
    last = np.minimum.accumulate(np.where(off, t, len(t))[::-1], axis=0)[::-1]
    active &= last - first + 1 >= MIN_HOLD
    on, _ = bounds(active)
    future = np.minimum.accumulate(np.where(on, t, len(t))[::-1], axis=0)[::-1]
    future = np.vstack((future[1:], np.full_like(future[:1], len(t))))
    return active, np.where((future < len(t)) & (future <= t + WINDOW), future, -1)


class Labels:
    @torch.no_grad()
    def __init__(self, robot, motion):
        m, dev = motion, motion.q.device
        self.sites = Sites(robot, m.kin, dev)
        self.box_count = max(1, int((m.terrain_boxes[..., 2] > -9).sum(-1).max()))
        face_ids = []
        pos, features = [], []
        for f in torch.arange(m.num_frames, device=dev).split(4096):
            box = m.terrain_boxes[m.clip_id[f], :self.box_count]
            gap, deep, body, normal, vel = self.sites(m.ref_state(f), box)
            # A knee can brace against the lip even when its center is outside
            # the box footprint. Project to the actual surface before testing z.
            dist, axis = scene_surface(body, box)
            target = body - dist[..., None] * axis
            height = target[..., 2]
            pos.append(target)
            vn = (vel * axis).sum(-1)
            speed = (vel - vn[..., None] * axis).norm(dim=-1)
            tops = box[..., 2] + box[..., 5]
            delta, face = (height[..., None] - tops[:, None]).abs().min(-1)
            face_ids.append(face.to(torch.int32))
            horizontal = (height.abs() < .001) | (delta < .001)
            ok = horizontal & (normal[..., 2] > .24) & (deep > -.04)
            # The retargeted second palm hovers 16-22 mm above the top.
            enter = ok & (gap.abs() < .015) & (vn.abs() < .15) & (speed < .25)
            enter[:, 4:6] = (ok & (gap.abs() < .024) & (vn.abs() < .15) & (speed < .25))[:, 4:6]
            stay = ok & (gap.abs() < .030) & (vn.abs() < .30) & (speed < .50)
            # 0 is floor. A change of tread ends the preceding support event.
            face_id = torch.where(height > .001, face + 1, 0)
            features.append(torch.stack((enter.byte(), stay.byte(), face_id.byte()), -1))
        self.face = torch.cat(face_ids)
        self.xyz = torch.cat(pos)
        a = torch.cat(features).cpu().numpy()
        active = np.zeros_like(a[..., 0], dtype=bool)
        index = np.full(active.shape, -1, np.int32)
        spans = []
        for i, (s, n) in enumerate(zip(m.clip_start.tolist(), m.clip_len.tolist())):
            sl = slice(s, s+n)
            valid, future = events(a[sl,:,0].astype(bool), a[sl,:,1].astype(bool), a[sl,:,2])
            active[sl] = valid
            index[sl] = np.where(future < 0, -1, future + s)
            high = valid & (a[sl, :, 2] > 0)
            support = np.flatnonzero(high.any(1))
            spans.append([s + support[0], s + support[-1]] if support.size else [s, s+n-1])
        self.spans = torch.tensor(spans, device=dev)
        self.active = torch.tensor(active, device=dev)
        self.next = torch.tensor(index, device=dev)
        self.which = torch.arange(9, device=dev)
        self.report = dict(frames=len(a), support_frames=dict(zip(BODIES, active.sum(0).tolist())),
                           future_frames=(index >= 0).sum(0).tolist())
        if not torch.isfinite(self.xyz).all():
            raise ValueError("Nonfinite contact label")
        print("ACP contacts", self.report, flush=True)

    def disable_flat_plan(self, motion):
        # Keep measured support and reference labels for diagnostics and the WM.
        flat = ~motion.clip_has_terrain[motion.clip_id]
        self.next.masked_fill_(flat[:, None], -1)

    def targets(self, f):
        i = self.next[f]
        return self.xyz[i.clamp_min(0), self.which], i >= 0
