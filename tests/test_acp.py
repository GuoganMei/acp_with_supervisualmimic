import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from partymimic import terrain
from partymimic.acp.geometry import Sites
from partymimic.acp.labels import events
from partymimic.acp.stage1 import Tracker, Stage1, contact_terms, contact_loss, reference_lanes
from partymimic.kinematics import Kinematics
from partymimic.motion import MotionLib
from partymimic.networks import WorldModel
from partymimic.robot import get_robot


class Contacts(unittest.TestCase):
    def test_time(self):
        enter = np.zeros((112, 2), bool)
        enter[1:10] = True
        enter[76:86, 0] = True
        enter[95:107, 0] = True
        stay = enter.copy()
        stay[86:90, 0] = True
        active, nxt = events(enter, stay, np.zeros_like(enter))
        self.assertEqual(active.sum(), 26)
        self.assertEqual(nxt[0, 0], -1)
        self.assertEqual(nxt[1, 0], 76)
        self.assertEqual(nxt[76, 0], 95)
        self.assertTrue((nxt[95:] == -1).all())
        self.assertTrue((nxt[:, 1] == -1).all())

    def test_map_and_gating(self):
        policy = Tracker()
        p, r = torch.tensor([[0., 0., .8]]), torch.eye(3)[None]
        xyz = torch.zeros(1, 9, 3)
        xyz[0, :, 0] = torch.tensor([.5, .81, .75, 0, 0, 0, 0, 0, 0])
        ok = torch.ones(1, 9, dtype=torch.bool)
        ok[0, 2] = False
        cmd = torch.randn(1, 3, requires_grad=True)
        box = torch.tensor([[.35, 0., .29, .8, .1, .29, torch.pi/2]])
        height, plan, _ = policy.inputs((p, r), box, xyz, ok, cmd)
        self.assertEqual(height.shape, (1,63))
        self.assertAlmostEqual(height[0, -1].item(), -.22, places=5)
        self.assertAlmostEqual(height[0, 0].item(), -.8, places=5)
        self.assertEqual(plan[0, 1:3].abs().sum(), 0)
        self.assertEqual(plan[0, 0, 0], .5)
        policy(torch.zeros(1,5,87), (p,r), box, xyz, ok, cmd).sum().backward()
        self.assertTrue((cmd.grad.abs() > 0).all())

    def test_dual_encoder_routing_and_gradients(self):
        tracker = Tracker(reference_dim=690)
        history = torch.randn(8, 5, 87, requires_grad=True)
        cmd = torch.randn(8, 3, requires_grad=True)
        goal = torch.randn(8, 690, requires_grad=True)
        state = (torch.zeros(8, 3), torch.eye(3).expand(8, -1, -1))
        box = torch.tensor(terrain.PARK).expand(8, -1)
        xyz, valid = torch.rand(8, 9, 3), torch.ones(8, 9, dtype=torch.bool)
        use_reference = reference_lanes(torch.arange(8))
        for rows in (use_reference[:4], use_reference[4:]):
            self.assertEqual(rows[::2].sum().item(), 1)
            self.assertEqual(rows[1::2].sum().item(), 1)
        inputs = (history, state, box, xyz, valid, cmd)
        mixed, alignment = tracker.mixed(*inputs, goal, use_reference, align=True)
        torch.testing.assert_close(mixed[~use_reference], tracker(*inputs)[~use_reference])
        torch.testing.assert_close(mixed[use_reference], tracker.reference_action(history, goal, cmd)[use_reference])
        changed, _ = tracker.mixed(*inputs, goal + .5, use_reference)
        torch.testing.assert_close(changed[~use_reference], mixed[~use_reference])
        self.assertGreater((changed[use_reference] - mixed[use_reference]).abs().max().item(), 0)
        for mask in (use_reference, ~use_reference):
            cmd_grad, = torch.autograd.grad(mixed[mask].square().sum(), cmd, retain_graph=True)
            self.assertTrue((cmd_grad[mask].abs().sum(0) > 0).all())
        self.assertEqual(alignment[use_reference].abs().sum().item(), 0)
        mixed.square().mean().backward(retain_graph=True)
        for module in (tracker.reference_encoder, tracker.contact_encoder, tracker.decoder):
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters()))
        tracker.zero_grad(set_to_none=True)
        history.grad = cmd.grad = goal.grad = None
        alignment.mean().backward()
        self.assertIsNone(history.grad)
        self.assertIsNone(cmd.grad)
        self.assertIsNone(goal.grad)
        self.assertTrue(all(p.grad is None for p in tracker.reference_encoder.parameters()))
        self.assertTrue(all(p.grad is None for p in tracker.decoder.parameters()))
        self.assertTrue(all(p.grad is not None and p.grad.abs().sum() > 0 for p in tracker.contact_encoder.parameters()))

    def test_contact_gradient(self):
        robot = get_robot("t3_27dof")
        sites = Sites(robot, Kinematics(robot, "cpu"), "cpu")
        p = torch.tensor([[.1, .05, .9]])
        r = torch.eye(3)[None]
        v = torch.zeros_like(p)
        q = torch.tensor([robot.default_joint_pos_list()])
        box = torch.tensor([terrain.PARK])
        def geom(x):
            return sites((x, r, v, v, q, q*0), box)
        p[:, 2] -= geom(p)[0][:, 0]
        target = geom(p)[2].detach()
        active = torch.arange(9)[None] < 2
        pred = torch.zeros(1, 18, requires_grad=True)
        def score(z):
            x = p + torch.stack((z*0, z*0, z))[None]
            return contact_terms(geom(x), target, active, x, r, p, r, pred).sum()
        z = torch.tensor(.012, requires_grad=True)
        score(z).backward()
        diff = (score(z+.0001)-score(z-.0001))/.0002
        self.assertLess(z.grad, 0)
        torch.testing.assert_close(z.grad, diff, rtol=.005, atol=.01)
        self.assertTrue((pred.grad[0,[0,1,9,10]] > 0).all())
        self.assertLess(score(torch.tensor(-.04)), score(z*0))
        print("Contact dR/dz, FD", z.grad.item(), diff.item())

    def test_head(self):
        x = torch.zeros(1, 2, 18, requires_grad=True)
        load = torch.zeros(1, 2, 9)
        load[0, 0, 4] = 120
        contact_loss(x, load, torch.tensor([[1., 0.]])).backward()
        self.assertEqual(x.grad[:,1].abs().sum(), 0)
        self.assertLess(x.grad[0,0,4], 0)
        self.assertLess(x.grad[0,0,13], 0)
        self.assertGreater(x.grad[0,0,6], 0)

    @unittest.skipUnless(os.getenv("PM_ACP_TEST_DIR"), "set PM_ACP_TEST_DIR to the V2 MM clips")
    def test_hand_and_wm(self):
        m, robot, stage = sample("cpu")
        f, k = torch.where(stage.labels.active[:, 4:6])
        f, k = f[::10], k[::10]+4
        s = m.ref_state(f)
        wm = WorldModel(27, 1, hidden=[128,128], structured=True, support_sites=9)
        torch.manual_seed(42)
        torch.nn.init.normal_(wm.net[-1].weight, std=.01)
        wm.requires_grad_(False)
        a = torch.zeros_like(s[4], requires_grad=True)
        s1, pred = wm.step_c(s, a, a.detach(), torch.ones(len(a),1))
        geo = stage.labels.sites(s1, m.terrain_boxes[m.clip_id[f], 0])
        mask = torch.arange(9)[None] == k[:,None]
        reward = contact_terms(geo, stage.labels.xyz[f], mask, *s1[:2], *s[:2], pred)
        both = torch.autograd.grad(reward.sum(), (s1[4], a), retain_graph=True)
        for grad in both:
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
        print("Hand-only gradients q, action", *[g.norm().item() for g in both])
        self.assertFalse(any(p.grad is not None for p in wm.parameters()))

    @unittest.skipUnless(torch.cuda.is_available() and os.getenv("PM_ACP_TEST_DIR"), "needs CUDA and V2 clips")
    @torch.no_grad()
    def test_solver_load(self):
        from partymimic.env import TrackingSim, make_sim
        with patch.multiple(terrain, enabled=True):
            m, robot, stage = sample("cuda:0")
            stage.mdp.acp = stage
            env = TrackingSim(make_sim(robot), 16, robot, m, stage.mdp, "cuda:0",
                              randomize=False, reset_noise=False, terrain_flat_split=True)
            mid = torch.where(stage.labels.active[:, 4:6].any(-1))[0]
            frames = torch.cat((torch.arange(8, device=mid.device), mid[::max(1,len(mid)//8)][:8]))
            env.reset(env.all_env_ids, frames)
            # Move hands and feet into light contact to exercise both collision categories.
            env.sim.data.qpos[:, 2] -= .025
            action = (m.q[frames] - env.default_q) / env.alpha
            out = env.step_core(action)
            loads = out["support"]
            print("Solver peak N", loads.amax(0).tolist())
            self.assertTrue(torch.isfinite(loads).all())
            self.assertGreater(loads[:8, :2].max(), 1.)
            self.assertEqual(loads[:8, 2:].max(), 0.)
            self.assertGreater(loads[8:, 4:6].max(), 1.)


def sample(device):
    from partymimic.dr import XiLayout
    from partymimic.mdp import MDP
    d = Path(os.environ["PM_ACP_TEST_DIR"])
    mapping = json.loads((d/"terrain.json").read_text())
    paths = [str(d/(next(n for n,v in mapping.items() if bool(v)==flag)+".npz")) for flag in (False,True)]
    robot = get_robot("t3_27dof")
    kin = Kinematics(robot, device)
    m = MotionLib(paths, kin, device, robot.load_motion)
    m.set_terrain(str(d))
    m.load_velocity_commands(str(d))
    mdp = MDP(kin, m, torch.tensor(robot.default_joint_pos_list(), device=device),
              XiLayout(robot, device).dim, robot.sensing, proprio_only=True)
    return m, robot, Stage1(robot, mdp, 32)
