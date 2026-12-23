"""Pure XY is an alternative command contract, including deployment and replay."""
from pathlib import Path
import shlex
from types import SimpleNamespace
import subprocess
import unittest

import numpy as np
import torch

from partymimic.acp.commands import encode_xy, flat_labels, future_frames, load_xy, reference_command
from partymimic.acp.goals import Goals
from partymimic.acp.hindsight import SuccessfulReplay
from partymimic.acp.planner import ContactActor, Planner, HISTORY
from partymimic.acp.post import PostTask
from partymimic.acp.post_reward import goal_terms
from partymimic.acp.stage1 import Tracker
from partymimic.acp.v5 import V5Tracker
from partymimic.terrain import PARK


class XY(unittest.TestCase):
    def test_single_contact_tracker(self):
        actor = Tracker(command_dim=2)
        self.assertEqual([m.out_features for m in actor.net if isinstance(m, torch.nn.Linear)],
                         [512, 256, 128, 27])
        self.assertEqual(sum(isinstance(m, torch.nn.ELU) for m in actor.net), 3)
        self.assertFalse(any("encoder" in name or "decoder" in name for name in actor.state_dict()))
        hist = torch.randn(2, 5, 87, requires_grad=True)
        state = torch.zeros(2, 3), torch.eye(3).expand(2, -1, -1)
        boxes = torch.tensor([PARK, PARK])
        points = torch.full((2, 9, 3), .1, requires_grad=True)
        valid = torch.ones(2, 9, dtype=torch.bool)
        valid[:, -1] = False
        xy = torch.randn(2, 2, requires_grad=True)
        args = (hist, state, boxes, points, valid, xy)
        _, features = actor.contact_features(*args)
        self.assertEqual(features.shape, (2, 527))
        torch.testing.assert_close(features[:, :435], actor.obs_norm(hist).flatten(1))
        torch.testing.assert_close(features[:, 498:-5], points[:, :-1].flatten(1))
        self.assertEqual(features[:, -5:-2].abs().sum(), 0.)
        torch.testing.assert_close(features[:, -2:], xy)
        act = actor(*args)
        self.assertEqual(act.shape, (2, 27))
        act.square().mean().backward()
        for t in (hist, points, xy, *actor.parameters()):
            self.assertTrue(t.grad.isfinite().all() and t.grad.abs().sum() > 0)
        self.assertEqual(points.grad[:, -1].abs().sum(), 0.)
        self.assertEqual(Tracker().net[0].in_features, 528)
        self.assertEqual(Tracker(690).contact_encoder[0].in_features, 528)
        with self.assertRaises(ValueError):
            Tracker(690, command_dim=2)

    def test_final_terrain_goals_are_per_clip_and_flat_is_unchanged(self):
        from tempfile import TemporaryDirectory
        names = ["box", "flat", "stairs", "sit_chair"]
        n = 100
        root = torch.arange(4*n*3, dtype=torch.float32).view(-1, 3) / 100
        motion = SimpleNamespace(names=names, num_frames=4*n, root_p=root,
                                 clip_start=torch.arange(4)*n, clip_len=torch.full((4,), n),
                                 clip_has_terrain=torch.tensor([True, False, True, True]),
                                 kin=SimpleNamespace(joint_names=["q"]))
        with TemporaryDirectory() as tmp:
            valid = np.arange(n) >= 5
            np.savez(Path(tmp)/"flat.npz", goal_xy=np.ones((n, 2)), goal_valid=valid,
                     body_pos_w=root[n:2*n, None].numpy(), fps=50, joint_names=["q"])
            load_xy(motion, tmp, 0)
            baseline = motion.goal_xy_w
            load_xy(motion, tmp, 0, terrain_goal="final")
            final = motion.goal_xy_w
            torch.testing.assert_close(final[n:2*n], baseline[n:2*n], rtol=0, atol=0)
            for i in (0, 2, 3):
                start, end = i*n, (i+1)*n
                self.assertFalse(torch.equal(baseline[start], final[start]))
                torch.testing.assert_close(final[start:end], root[end-1, :2].expand(n, 2), rtol=0, atol=0)
            load_xy(motion, tmp, 42, terrain_goal="final")
            torch.testing.assert_close(final, motion.goal_xy_w, rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, "terrain goal"):
                load_xy(motion, tmp, 0, terrain_goal="unknown")

    def test_post_rejects_other_goal_parent(self):
        task = PostTask.__new__(PostTask)
        task.xy_goal = True
        task.args = SimpleNamespace(acp_terrain_goal="final")
        with self.assertRaisesRegex(ValueError, "terrain goal mismatch"):
            task.initialize(dict(args={"acp_command": "goal_xy"}), None, None)

    def test_relative_and_gradient(self):
        p = torch.tensor([[1., 1., .9]] * 3, requires_grad=True)
        rot = torch.tensor([[[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]]).repeat(3, 1, 1)
        target = torch.tensor([[1., 1.15], [3., 1.], [1., 1.]])
        m = SimpleNamespace(goal_xy_w=target)
        cmd = reference_command(m, (p, rot), torch.arange(3))
        torch.testing.assert_close(cmd, torch.tensor([[.5, 0.], [0., -1.], [0., 0.]]))
        self.assertAlmostEqual(encode_xy((p, rot), target, .5)[0, 0].item(), .3, places=6)
        cmd.sum().backward()
        self.assertTrue(p.grad.isfinite().all() and p.grad.abs().sum() > 0)

    def test_labels(self):
        i = future_frames("stairs", 999, 0)
        np.testing.assert_array_equal(i, future_frames("stairs", 999, 0))
        self.assertTrue(np.all((i >= np.minimum(998, np.arange(999)+25)) & (i <= np.arange(999)+75)))
        self.assertTrue((i[-25:] == 998).all())
        clip = dict(goal_xy=np.array([[6., 4.], [0., 0.]]), goal_valid=np.array([True, False]),
                    body_pos_w=np.array([[[4., 4., .9]], [[5., 4., .9]]]))
        np.testing.assert_equal(flat_labels(clip, 2, "mm"), [[6, 4], [5, 4]])
        with self.assertRaises(ValueError):
            flat_labels(dict(velocity_command=np.ones((2, 3))), 2, "mm")

    def test_transfer_deploy_and_replay(self):
        n = 3
        cfg = dict(robot="t3_27dof", acp=True, acp_v5=True, acp_dual_encoder=True,
                   acp_svm_goal=True, hist=10, acp_command="goal_xy")
        tracker = V5Tracker(svm=True, command_dim=2)
        parent = dict(args=cfg, pi=tracker.state_dict())
        with self.assertRaisesRegex(ValueError, "mismatch"):
            ContactActor().from_stage1(parent)
        actor = ContactActor(2).from_stage1(parent)
        planner = Planner(2)
        self.assertEqual(actor.contact_encoder[0].in_features, 962)
        state = torch.zeros(n, 3), torch.eye(3).repeat(n, 1, 1)
        hist = torch.randn(n, 10, 87)
        boxes = torch.tensor([PARK]*n)
        route = torch.tensor([[.25, 0., .85, 0., 0., 1., 0.]]*n)
        cmd = encode_xy(state, route[:, :2], .5)
        obs, height, features = actor.sense(hist, state, boxes, cmd)
        self.assertEqual(features.shape, (n, 624))
        torch.testing.assert_close(features[:, HISTORY:HISTORY+2], cmd)
        pts, mask = torch.zeros(n, 9, 3), torch.zeros(n, 9, dtype=torch.bool)
        torch.testing.assert_close(tracker(hist, state, boxes, pts, mask, cmd),
                                   actor(actor.pack(obs, height, pts, cmd)))
        loss = sum(planner.loss(features, pts, mask))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        task = PostTask.__new__(PostTask)
        task.xy_goal, task.stage, task.actor, task.planner = True, 3, actor, planner
        task.m = SimpleNamespace(goal_xy_w=torch.randn(n, 2))
        task.boxes = lambda b: b
        route[:, 3:5] = torch.tensor([2.9, 10.])
        act, _, f, _ = task.action(hist, state, boxes, torch.arange(n), route, torch.ones(n, dtype=torch.bool))
        torch.testing.assert_close(f, features)
        torch.testing.assert_close(act, actor.act(planner, hist, state, boxes, cmd)[0])
        r = SuccessfulReplay("cpu", stage=3, kinds=4, input_dim=624, seed=0, per_kind=1, per_tile=1)
        sample = torch.zeros(1, *r.samples.shape[1:], dtype=r.samples.dtype)
        sample[0, :n, :624] = f
        r.add(sample, torch.tensor([[n, 33, 1.]]), torch.tensor([True]))
        inputs = r.sample(4)[0]
        self.assertEqual(inputs.shape, (4, 624))
        torch.testing.assert_close(inputs[:, HISTORY:HISTORY+2], cmd[:1].expand(4, 2))

    def test_no_heading_or_cruise(self):
        goals = Goals(8, "cpu", xy_goal=True, kinds=4)
        _, route, _ = goals.draw()
        self.assertEqual(route[:, 3:5].abs().sum(), 0.)
        rot = torch.eye(3)[None]
        v, q = torch.zeros(1, 3), torch.zeros(1, 27)
        state = (v, rot, v, v, q, q)
        def stand(yaw):
            route = torch.tensor([[.1, 0., 0., yaw, 1., 0., 0.]])
            return goal_terms(state, route, torch.ones(1, 9), q, rot, v, torch.zeros(1, 2, 3),
                              q, q, True, xy_goal=True)["standatgoal"]
        self.assertGreater(stand(0.), 0)
        torch.testing.assert_close(stand(0.), stand(3.))

    def test_release_parameters(self):
        for stage in (1, 2, 3):
            def args(suffix):
                path = Path(__file__).resolve().parents[1] / f"configs/dlc/t3_acp_stage{stage}{suffix}.sh"
                out = subprocess.check_output(["bash", str(path), "--dry-run"], text=True)
                return shlex.split(out.splitlines()[-1])[2:]
            old, new = args(""), args("_goal_xy")
            if stage in (1, 2):
                final = args("_goal_xy_final")
                self.assertEqual(final[3:5], ["--acp_terrain_goal", "final"])
                self.assertEqual(final[:3]+final[5:], new)
            self.assertNotIn("--acp_command", old)
            self.assertEqual(new[1:3], ["--acp_command", "goal_xy"])
            del new[1:3]
            if stage > 1:
                old[old.index("--init")+1] = new[new.index("--init")+1]
                old[old.index("--acp_cmd_weight")+1] = "0"
            self.assertEqual(old, new)
