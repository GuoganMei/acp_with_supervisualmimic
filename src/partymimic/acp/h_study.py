"""Opt-in T3 Stage 2 Goal XY studies. No extra input to the deployed policy."""

import json
import math
from pathlib import Path

import torch

from .planner import reference_targets

ALIGNED = ("H1", "H2", "H3", "H6", "H7")
PLANNER_ONLY = ("H2", "H6")
FLAT_HYBRID = ("H4", "H7")
START_BANK = ("H3", "H7")
MODEL_GUIDED = ("H6", "H7")


def validate(parser, args):
    name = getattr(args, "acp_h_study", None)
    tuning = ("acp_h_unlock", "acp_h_model_batch", "acp_h_model_horizon", "acp_h_ratio", "acp_h_progress")
    if not name:
        if any(hasattr(args, k) for k in tuning):
            parser.error("H-study tuning requires --acp_h_study")
        return
    if not (
        args.acp_stage == 2
        and getattr(args, "acp_command", None) == "goal_xy"
        and getattr(args, "acp_terrain_goal", None) == "final"
        and getattr(args, "acp_latent_dim", 32) == 32
        and getattr(args, "acp_stage2_variant", None) == "l_body"
        and args.acp_planner_supervision == "reference"
        and not any(
            getattr(args, k, False)
            for k in (
                "acp_flat_reference_reward",
                "acp_goal_progress_weight",
                "acp_flat_teacher_weight",
                "acp_forward_view",
                "pipeline",
            )
        )
    ):
        parser.error("H groups require G3 final-XY Stage 2, 32-D l_body and reference supervision")
    if name in MODEL_GUIDED:
        if not (
            1 <= getattr(args, "acp_h_model_horizon", 0) <= args.horizon
            and 0 < getattr(args, "acp_h_model_batch", 0) <= args.pi_batch
            and 0 < getattr(args, "acp_h_ratio", 0) <= 1
            and 0 < getattr(args, "acp_h_progress", 0) <= 1
        ):
            parser.error("H6/H7 require a finite planner gradient cap, progress weight and model batch/horizon")
    elif any(hasattr(args, k) for k in tuning[1:]):
        parser.error("Planner guidance is restricted to H6 and H7")
    if name == "H7":
        if not (0 < getattr(args, "acp_h_unlock", 0) < args.iterations and args.pi_opt == "muon"):
            parser.error("H7 requires a positive unlock step before training ends and the gated Muon optimizer")
    elif hasattr(args, "acp_h_unlock"):
        parser.error("Only H7 uses the encoder unlock schedule")


def stationary(m, f):
    """No command and settled on flat ground. A zero translation during an active turn is not idle."""
    return (
        ~m.clip_has_terrain[m.clip_id[f]]
        & ~m.h_valid[f]
        & (m.root_v[f, :2].square().sum(-1) < 0.12**2)
        & (m.root_w[f, 2].abs() < 0.35)
    )


def local_targets(m, labels, state, f):
    """Return the labels in the actual yaw frame.

    For flat samples rebase each target's XY and heading to the robot. Rebasing to world and
    transforming back to the actual frame cancel. Z always uses the real pelvis height.
    Obstacle targets stay on their original world surfaces. Visibility is applied last.
    """
    points, valid = labels.targets(f)
    flat = ~m.clip_has_terrain[m.clip_id[f]]
    origin = torch.cat((m.root_p[f, :2], state[0][:, 2:]), -1)
    p = torch.where(flat[:, None], origin, state[0])
    r = torch.where(flat[:, None, None], m.root_R[f], state[1])
    return reference_targets((p, r), points, valid & ~stationary(m, f)[:, None])


def plan_score(score, plan, state, support, idle):
    """An empty walking plan carries zero credit. Quiet standing needs actual bilateral support."""
    speed2 = state[2][:, :2].square().sum(-1)
    spin = state[3][:, 2].square()
    balance = support[:, :2].amin(-1)
    stand = 1.5 * balance * torch.exp(-speed2 / 0.12**2 - spin / 0.5**2)
    nonempty = plan.ne(0).any(-1).any(-1)
    return torch.where(idle, torch.where(nonempty, 0.0, stand), torch.where(nonempty, score, 0.0))


class StartSampler:
    """Assign persistent flat lanes, guaranteeing transition shares even with unequal episode lengths."""

    kinds = ("walk", "start", "stop", "turn", "hold")

    def __init__(self, motion, n, directory, group, *, right_foot_only=False, all_flat_starts=False):
        self.m = m = motion
        self.nflat = n // 2
        self.forward_only = group == "G10"
        self.combo = group in ("H7", "G10")
        device = m.q.device

        def array(x):
            return torch.tensor(x, device=device, dtype=torch.long)

        with (Path(directory).parent / "h_windows.json").open() as file:
            bank = json.load(file)
        ids = {name: i for i, name in enumerate(m.names)}
        starts = m.clip_start.tolist()
        lengths = m.clip_len.tolist()
        flat = (~m.clip_has_terrain).tolist()

        def frames(key):
            data = []
            for name, indices in bank[key].items():
                i = ids[name]
                if not flat[i] or min(indices) < 0 or max(indices) + 100 >= lengths[i]:
                    raise ValueError(f"Invalid {key} window for {name}")
                data.extend(starts[i] + offset for offset in indices)
            return array(data)

        self.walk, self.stop = frames("walk"), frames("stop")
        self.hold = array([ids[name] for name in bank["hold"]])
        self.start, self.turn = (array([ids[x["name"]] for x in bank[k]]) for k in ("start", "turn"))
        if self.forward_only:
            forward = [row["name"] for row in bank["start"] if abs(row["angle"]) <= math.pi / 8]
            if right_foot_only:
                manifest = Path(__file__).resolve().parents[3] / "configs/acp/g10_forward_start_feet.json"
                feet = json.loads(manifest.read_text())
                forward = [name for name in forward if feet[name]["foot"] == "right"]
            self.start = array([ids[name] for name in forward])
        self.original = array([i for i, name in enumerate(m.names) if flat[i] and not name.startswith("zz_h_")])
        for pool in (self.walk, self.stop, self.start, self.turn, self.hold, self.original):
            if not len(pool):
                raise ValueError("Empty H3/H7 flat pool")
        for pool in (self.start, self.turn):
            if not (
                bool((m.clip_len[pool] == 271).all())
                and not bool(m.h_valid[m.clip_start[pool] + 149].any())
                and bool(m.h_valid[m.clip_start[pool] + 150].all())
            ):
                raise ValueError("Invalid 150-tick idle prefix or missing real start goal")
        lanes = torch.arange(n, device=device)
        # H3 is 50/25/10/10/5. H7 keeps 75% of the original flat sampling.
        # Split the 25% augmented lanes 3:1 between straight/oblique starts and turning starts.
        cuts = [0.75, 0.9375, 0.9375, 1.0] if self.combo else [0.50, 0.75, 0.85, 0.95]
        if self.forward_only:
            cuts = [0.0 if all_flat_starts else 0.75, 1.0, 1.0, 1.0]
            print(f"G10 forward start clips: {len(self.start)}", flush=True)
        self.kind = (lanes[:, None] >= array([round(self.nflat * x) for x in cuts])).long().sum(-1)
        self.kind = torch.where(lanes < self.nflat, self.kind, 5)
        self.start_lane = (self.kind == 1) | (self.kind == 3)
        self.counts = torch.bincount(self.kind, minlength=6).tolist()
        self.stats = torch.zeros(6, device=device, dtype=torch.long)
        self.at_go = torch.zeros(6, device=device, dtype=torch.long)
        print("H flat lanes (ordinary, start, stop, turn-start, hold, terrain)", self.counts, flush=True)

    def sample(self, ids):
        m = self.m

        def draw(pool):
            return pool[torch.randint(len(pool), ids.shape, device=ids.device)]

        kind = self.kind[ids]
        wait = torch.randint(25, 151, ids.shape, device=ids.device)
        start = m.clip_start[torch.where(kind == 3, draw(self.turn), draw(self.start))] + 150 - wait
        if self.combo:
            clip = draw(self.original)
            ordinary = (
                m.clip_start[clip]
                + (torch.rand_like(ids, dtype=torch.float32) * 0.98 * (m.clip_len[clip] - 1)).long()
            )
        else:
            hold = draw(self.hold)
            off = (torch.rand_like(ids, dtype=torch.float32) * (m.clip_len[hold] - 101)).long()
            ordinary = torch.where(
                kind == 4, m.clip_start[hold] + off, torch.where(kind == 2, draw(self.stop), draw(self.walk))
            )
        return torch.where(self.start_lane[ids], start, ordinary)

    def timeout(self, step):
        # Walk/stop/hold use closed 2 s windows. Other episodes run to their real clip end.
        return (self.kind < 5) & ~self.start_lane & (step >= 100) & (not self.combo)

    def reset_pose(self, ids, frames, state):
        # Play starts from a level pelvis, q0 and zero velocity. Preserve the sampled
        # reference translation and azimuth. Leave random motor parameters active.
        mask = self.start_lane[ids]
        p, r, v, w, q, qd = state
        from .goals import STAND

        pose_frame = self.m.clip_start[self.m.clip_id[frames]] if self.forward_only else frames
        z = p.new_full((len(p), 1), STAND + 0.005)
        return (
            torch.where(mask[:, None], torch.cat((self.m.root_p[pose_frame, :2], z), -1), p),
            torch.where(mask[:, None, None], self.m.root_R[pose_frame], r),
            torch.where(mask[:, None], 0.0, v),
            torch.where(mask[:, None], 0.0, w),
            torch.where(mask[:, None], self.m.q[pose_frame], q),
            torch.where(mask[:, None], 0.0, qd),
        )

    def observe(self, f):
        phase = f - self.m.clip_start[self.m.clip_id[f]]
        self.stats.add_(self.kind.new_zeros(6).scatter_add_(0, self.kind, torch.ones_like(self.kind)))
        self.at_go.scatter_add_(0, self.kind, (self.start_lane & (phase == 150)).long())

    def log(self):
        x = {
            "flat_lane_counts": self.counts,
            "observed_steps": self.stats.tolist(),
            "start_goal_events": self.at_go.tolist(),
        }
        self.stats.zero_()
        self.at_go.zero_()
        return x
