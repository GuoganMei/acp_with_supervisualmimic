"""Verify G against the original PartyMimic kernels and the E support convention."""
import os
import unittest

import torch

from partymimic.acp.hybrid_reward import HybridReward
from partymimic.motion import CONTROL_DT
from partymimic.mdp import RewardCfg
from test_acp import sample


@unittest.skipUnless(os.getenv("PM_ACP_TEST_DIR"), "needs V2 clips")
class Hybrid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        m, _, stage = sample("cpu")
        cls.mdp = stage.mdp
        cls.mdp.cfg = RewardCfg(body_pos_std=.105, body_ori_std=.14, root_pos_std=.105, root_ori_std=.14)
        cls.g = HybridReward(stage)
        foot = torch.where(stage.labels.active[:, :2].any(-1) & ~m.clip_has_terrain[m.clip_id])[0]
        hand = torch.where(stage.labels.active[:, 4:6].any(-1) & (stage.labels.xyz[:, 4:6, 2] > .5).any(-1))[0]
        assert len(foot) and len(hand)
        cls.f = torch.cat((foot[:4], hand[:4]))

    def test_party_terms(self):
        f, g = self.f, self.g
        p, r, v, w, q, qd = g.m.ref_state(f)
        s = (p + .035, r, v + .3, w + .2, q + .07, qd + .6)
        a = torch.ones_like(q) * .1
        t = g.terms(s, f, a, -a, a, measured=g.active[f] * 2.)
        original = self.mdp.reward(s, f, a, -a) / CONTROL_DT
        keys = ("body_pos", "body_ori", "body_linvel", "body_angvel", "root_ori",
                "action_rate", "joint_limit")
        torch.testing.assert_close(sum(t[k] for k in keys) + .5*t["root_pos"], original)
        torch.testing.assert_close(t["action_rate_2nd"], torch.full_like(original, -.02*.4**2*27))
        torch.testing.assert_close(t["joint_pos"], torch.full_like(original, torch.exp(torch.tensor(-.07**2*27/4))))
        self.assertEqual(len(t), 13)
        self.assertAlmostEqual(g.step_max, .205)

    def test_force_vs_prediction_and_gradients(self):
        f, g = self.f, self.g
        s = tuple(x.detach().requires_grad_() for x in g.m.ref_state(f))
        a = torch.zeros_like(s[4], requires_grad=True)
        args = (s, f, a, torch.ones_like(a)*.1, a.detach(), None, None)
        present = g.active[f]
        real = g.reward(*args, measured=present.float()*2)
        logits = (present.float()*2-1)*30
        imag = g.reward(*args, prediction=torch.cat((logits, logits), -1))
        torch.testing.assert_close(real, imag)
        self.assertTrue((real <= g.step_max).all())
        pred = torch.zeros(len(f), 18, requires_grad=True)
        score = g.reward(*args, prediction=pred)
        score.sum().backward()
        for x in (*s, a, pred):
            self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue((pred.grad[:, :9][~present] < 0).all())
        self.assertGreater(pred.grad[:, 4:6].max().item(), .0001)
        self.assertEqual(pred.grad[:, 9:].abs().sum().item(), 0.)
        self.assertGreater(a.grad.norm().item(), 0.)

    def test_slip_and_wrong_surface(self):
        f, g = self.f, self.g
        p, r, v, w, q, qd = g.m.ref_state(f)
        a = torch.zeros_like(q)
        def run(z, vx):
            s = (p + torch.tensor([0., 0., z]), r, torch.zeros_like(v) + torch.tensor([vx, 0., 0.]),
                 w*0, q, qd*0)
            return g.terms(s, f, a, a, a, measured=g.active[f]*2.)
        still, slip, high = run(0., 0.), run(0., .3), run(.3, 0.)
        torch.testing.assert_close(still["foot_slip"], .25*g.active[f, :2].float().mean(-1))
        torch.testing.assert_close(slip["foot_slip"], still["foot_slip"]*torch.exp(torch.tensor(-1.)))
        self.assertTrue((still["contact_label"] > high["contact_label"]).all())
