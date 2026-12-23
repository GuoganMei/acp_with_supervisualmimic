"""Measure teacher/student disagreement on the same physical states, without feeding labels to the student.

Run from the repository root with PYTHONPATH=src:motion_matching:. and the paired XY bundle.
"""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from acp_play import Player
from partymimic.acp.svm_goal import svm_goal
from scripts.compare_acp_stage1_xy import native, read_report
from scripts.eval_acp_goal_xy import FIXTURES, rollout


class ObservedPlayer(Player):
    def begin(self):
        palm = self.labels.active[:, 4:6] & (self.labels.xyz[:, 4:6, 2] > .5)
        self.onset = int(torch.where(palm.any(-1))[0][0])
        if not (100 <= self.onset <= len(self.pose)-101):
            raise ValueError(f"Missing two-second approach or support window for {self.name}")
        self.errors = {"approach": [], "support": []}
        self.first_plan = None
        self.palm_ticks = 0

    def step(self, command=None):
        f = self.f
        dt = f - self.onset
        sample = -100 <= dt < 100 and dt % 5 == 0
        if sample:
            state = self.state()
        if not super().step(command):
            return False
        if -50 <= dt < 100:
            # At least one palm bearing vertical load on the top of the 58 cm obstacle.
            self.palm_ticks += int(((self.load_n[4:6] > 1) & (abs(self.actual[4:6, 2] - .58) < .04)).any())
        if sample:
            # Play has integrated physics. History, command and previous action still refer to f.
            frame = torch.tensor([f])
            cmd = torch.as_tensor(self.command, dtype=torch.float32)[None]
            args = (state, self.scene_box, *self.labels.targets(frame), cmd)
            _, plan, _ = self.actor.inputs(*args)
            if self.first_plan is None and plan[0, 4:6].ne(0).any():
                self.first_plan = dt
            student = self.actor(self.history[None], *args)[0].clamp(-20, 20).numpy()
            goal = svm_goal(self.motion, frame, state)
            teacher = self.teacher(self.history[None], goal, cmd)[0].clamp(-20, 20).numpy()
            np.testing.assert_array_equal(self.prev, student if self.encoder == "contact" else teacher)
            delta = (teacher - student) * self.scale
            self.errors["approach" if dt < 0 else "support"].append(np.square(delta))
            if dt == 0:
                self.xy_onset = float(np.linalg.norm(state[0][0, :2].numpy() - self.pose[f, :2]))
        return True

    def measurements(self):
        assert all(len(rows) == 20 for rows in self.errors.values())
        return dict(first_reference_palm=self.onset, first_plan_offset=self.first_plan,
                    root_error_at_onset_m=self.xy_onset, palm_top_ticks=self.palm_ticks,
                    **{name + "_pd_rmse_rad": float(np.sqrt(np.mean(err))) for name, err in self.errors.items()})


@torch.inference_mode()
def measure(checkpoint, clips, report):
    torch.set_num_threads(1)
    expected = read_report(report)
    data = native(expected)
    sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if sha != expected["sha256"]:
        raise ValueError("Checkpoint differs from original evaluation")
    role = expected["policy"]
    with contextlib.redirect_stdout(io.StringIO()):
        p = ObservedPlayer(SimpleNamespace(ckpt=checkpoint, clips=clips, terrain="box58",
                                           clip=None, start_frame=0, acp_encoder=role))
        if not p.dagger or p.teacher is None or p.iteration != expected["iteration"] or p.encoder != role:
            raise ValueError("Requires the paired direct DAgger checkpoint used for this report")
        rows = []
        for name in json.loads(FIXTURES.read_text())["box"]:
            p.box, p.index = 1, p.clips[1].index(name)
            p.load(0)
            p.begin()
            outcome = rollout(p, None)
            if not all(data['box', name][key] == value for key, value in outcome.items()):
                raise ValueError(f"Instrumented rollout differs from the original for {name}")
            rows.append(dict(clip=name, passed=outcome["passed"], above=outcome["above"], **p.measurements()))
    return dict(iteration=p.iteration, policy=role, method=p.dagger, sha256=sha, trials=rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkpoint", "clips", "report", "output"):
        ap.add_argument(arg, type=Path)
    opts = ap.parse_args()
    results = measure(opts.checkpoint, opts.clips, opts.report)
    opts.output.write_text(json.dumps(results, allow_nan=False, indent=2) + "\n")
    print(opts.output, len(results["trials"]))
