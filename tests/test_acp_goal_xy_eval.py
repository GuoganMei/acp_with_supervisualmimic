"""Keep endpoint ablation scores independent of the command labels."""

import json
import unittest
from types import SimpleNamespace

import numpy as np

from scripts.eval_acp_goal_xy import FIXTURES, cases, evaluate, outcome, summarize
from scripts.compare_acp_stage1_xy import compare


class EndpointCases(unittest.TestCase):
    def test_box_extension_preserves_fixed_trials_and_other_tasks(self):
        fixture = json.loads(FIXTURES.read_text())
        p = SimpleNamespace(
            free=False,
            clips=([f"mm__xy_{n}" for n in range(16)],
                   ["extra_b", *fixture["box"], "extra_a"],
                   [*fixture["stairs"], *(f"stairs_down__{n}" for n in range(14))]),
            dataset_chair="sit_walk_turn",
        )
        fixed, full = list(cases(p)), list(cases(p, all_boxes=True))
        self.assertEqual(len(fixed), 77)
        self.assertEqual([t for t in full if t[0] != 1], [t for t in fixed if t[0] != 1])
        self.assertEqual([t[1] for t in full if t[0] == 1], fixture["box"] + ["extra_a", "extra_b"])
        p.clips[1].remove(fixture["box"][0])
        with self.assertRaisesRegex(ValueError, "missing fixed"):
            list(cases(p, all_boxes=True))
        for flag in ("quick", "free"):
            with self.assertRaisesRegex(ValueError, "complete paired"):
                evaluate(None, None, **{flag: True}, all_boxes=True)

    def test_compare_matches_clips_and_excludes_duplicate_endpoint_replays(self):
        def sample(name, error, ok):
            return dict(clip=name, task="flat", mode="native", stable=ok, joint_rmse_rad=error,
                        arms_rmse_rad=error, legs_rmse_rad=error, mean_pose_rmse_rad=error,
                        slip_m_s=error, mean_xy_m=error)
        config = dict(stage=1, iteration=1000, quick=False, terrain_goal="final", sha256="x")
        a = dict(config, trials=[sample("a", .1, True), sample("b", .4, False)])
        b = dict(config, trials=[sample("b", .3, True), sample("a", .2, False),
                                 dict(sample("b", .8, True), mode="common_final")])
        result = compare(a, b)
        self.assertEqual(result["tasks"]["flat"]["count"], 2)
        self.assertEqual(result["tasks"]["flat"]["gained"], 1)
        self.assertEqual(result["tasks"]["flat"]["lost"], 1)
        self.assertEqual(result["flat"]["joint_rmse_rad"]["lower"], 1)
        self.assertAlmostEqual(result["flat"]["joint_rmse_rad"]["delta"], 0.)
        for change in (dict(iteration=500), dict(terrain_goal="lookahead"), dict(quick=True),
                       dict(trials=b["trials"][:1]), dict(trials=b["trials"] * 2)):
            with self.assertRaises(ValueError):
                compare(a, dict(b, **change))

    def test_teacher_evaluation_requires_a_reference(self):
        with self.assertRaisesRegex(ValueError, "paired Stage 1"):
            evaluate(None, None, free=True, policy="reference")

    def setUp(self):
        self.q = np.zeros((100, 34))
        self.q[:, 0] = np.linspace(0.0, 4.0, 100)
        self.q[:, 2:4] = [0.83, 1.0]
        self.force = np.zeros((100, 9))
        self.cop = np.zeros((100, 9, 3))

    def score(self, task, box):
        return outcome(task, [box], self.q, self.force, self.cop)

    def test_vault_cannot_pass_by_walking_around(self):
        box = [2.0, 0.0, 0.29, 0.8, 0.4575, 0.29, -np.pi / 2]
        self.assertFalse(self.score(1, box)["passed"])
        self.q[40:60, 2] = 1.31
        self.assertTrue(self.score(1, box)["passed"])
        self.q[46, 1] = 1.1
        self.assertFalse(self.score(1, box)["passed"])
        self.q[46, 1] = 0.0
        self.q[-1, 2] = 0.21
        self.assertFalse(self.score(1, box)["passed"])

    def test_ascent_needs_last_twenty_ticks_on_top(self):
        landing = [3.5, 0.0, 0.45, 1.0, 0.65, 0.45, 0.0]
        self.q[-19:, 2] += 0.9
        self.assertFalse(self.score(2, landing)["passed"])
        self.q[-20, 2] += 0.9
        self.assertTrue(self.score(2, landing)["passed"])
        self.q[-1, 1] = 0.8
        self.assertFalse(self.score(2, landing)["passed"])

    def test_descent_needs_direct_route_tread_contacts_and_floor_landing(self):
        steps = [[2., 0., .08, .25, .5, .08, 0.],
                 [1.5, 0., .16, .25, .5, .16, 0.],
                 [.25, 0., .24, 1., .5, .24, 0.]]
        self.q[:32, 2] += .48
        self.q[32:44, 2] += .32
        self.q[44:56, 2] += .16
        self.cop[33:40, 0] = [1.5, 0., .32]
        self.cop[46:53, 0] = [2., 0., .16]
        self.cop[-20:, 0] = [3., 0., 0.]
        def passes():
            return outcome(2, steps, self.q, self.force, self.cop, descending=True)["passed"]
        self.force[-20:, 0] = 30.
        self.assertFalse(passes())
        self.force[33:53, 0] = 30.
        self.assertTrue(passes())
        self.q[40, 1] = .65
        self.assertFalse(passes())
        self.q[40, 1] = 0.
        self.force[-20:, 0] = 0.
        self.assertFalse(passes())

    def test_seat_must_support_pelvis(self):
        seat = [4.0, 0.0, 0.358, 0.2, 0.25, 0.024, 0.0]
        self.q[-20:, 2] = 0.48
        self.cop[-20:, 8] = [4.0, 0.01, 0.382]
        self.force[-9:, 8] = 100.0
        self.assertFalse(self.score(3, seat)["passed"])
        self.force[-10, 8] = 100.0
        self.assertTrue(self.score(3, seat)["passed"])
        self.cop[-20:, 8, 2] = 0.75
        self.assertFalse(self.score(3, seat)["passed"])

    def test_do_not_pool_native_and_common(self):
        rows = [
            {"mode": mode, "task": "box", "stable": True, "passed": passed}
            for mode, passed in (("native", False), ("common_final", True))
        ]
        summary = summarize(rows)
        self.assertEqual(summary["native"]["box"]["passed"], 0)
        self.assertEqual(summary["common_final"]["box"]["passed"], 1)
