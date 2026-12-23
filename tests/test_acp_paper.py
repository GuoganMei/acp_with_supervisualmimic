import math
import os
import unittest
from unittest.mock import patch

import torch

from partymimic import terrain
from partymimic.acp.paper_reward import PaperReward, weighted_terms
from partymimic.dr import XiLayout


class TableThree(unittest.TestCase):
    def test_values(self):
        # Root displaced by 0.5 m, rotated by 90 degrees. One *inactive*
        # link is displaced by another 0.5 m. One hit and one false positive.
        z = torch.zeros(1, 3)
        r = torch.eye(3)[None]
        turn = torch.tensor([[[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]])
        q = torch.tensor([[math.tau+.4, -.3]])
        v = torch.tensor([[1.,0.,0.]])
        xyz = torch.zeros(1,9,3)
        xyz[...,0] = .5
        xyz[:,7,0] = 1.
        a = torch.tensor([[1.,-1.]])
        support = torch.tensor([[1.,1.,0.,0.,0.,0.,0.,0.,0.]], requires_grad=True)
        active = torch.tensor([[True,False,True,False,False,False,False,False,False]])
        def calc(speed):
            return weighted_terms((v/2,turn,2*v,3*v,q,torch.tensor([[10.,-9.5]])),
                                  (z,r,speed*v,z,q*0,q*0),xyz,xyz*0,xyz*2,support,active,
                                  (a, a*.5, -a), (a*30, a*20), (-a.abs(), a.abs(), a.abs()*10))
        terms = calc(1.)
        expected = dict(track_base_pos=3*math.exp(-1-math.pi**2/4), track_base_vel=math.exp(-2),
                        track_joint_pos=2.5*math.exp(-.25/4), track_joint_vel=.5*math.exp(-1.9025),
                        track_contact_label=0., track_contact_pos_base=2*math.exp(-.25),
                        track_contact_pos_global=math.exp(-3), action_rate=-.05, action_rate_2nd=-.1,
                        joint_torque=-.008, torque_limits=-.020, dof_pos_limits=-10*(math.tau-.6),
                        dof_vel_limits=-1.5, contact_acc=-.1)
        self.assertEqual(terms.keys(), expected.keys())
        for k, value in expected.items():
            self.assertAlmostEqual(terms[k].item(), value, places=5, msg=k)
        still = calc(.1)
        self.assertEqual(still["track_contact_pos_global"].item(), 1)
        self.assertAlmostEqual(still["track_base_pos"].item(), 3*math.exp(-math.pi**2/4), places=5)
        terms["track_contact_label"].backward()
        torch.testing.assert_close(support.grad, (2*active.float()-1)*5/9)

    @unittest.skipUnless(os.getenv("PM_ACP_TEST_DIR"), "needs V2 clips")
    def test_rollout(self):
        from test_acp import sample
        m, robot, stage = sample("cpu")
        layout = XiLayout(robot, "cpu")
        paper = PaperReward(stage, robot, layout)
        start = torch.tensor([0, int(m.clip_start[1])+100])
        f = torch.cat([start+i for i in (1,2,3)])
        xi = torch.ones(6, layout.dim)
        xi[:,1:28] = 0.
        a = torch.zeros(6,27, requires_grad=True)
        pred = torch.zeros(6,18, requires_grad=True)
        s = m.ref_state(f)
        s[4].requires_grad_()
        initial = m.ref_state(start)
        score = paper.reward(s, f, a, a, a, initial, xi, prediction=pred)
        each = []
        for i in range(0,6,2):
            k = slice(i,i+2)
            each.append(paper.reward(tuple(x[k] for x in s), f[k], a[k], a[k], a[k],
                                     m.ref_state(f[k]-1), xi[k], prediction=pred[k]))
        torch.testing.assert_close(score, torch.cat(each))
        score.sum().backward()
        torch.testing.assert_close(pred.grad[:,:9], .02 * 5/9 * .25 * (2*paper.active[f].float()-1))
        for g in (s[4].grad, a.grad):
            self.assertTrue(torch.isfinite(g).all() and g.abs().sum() > 0)

    @unittest.skipUnless(torch.cuda.is_available() and os.getenv("PM_ACP_TEST_DIR"), "needs CUDA and clips")
    @torch.no_grad()
    def test_motors_and_resets(self):
        from test_acp import sample
        from partymimic.env import TrackingSim, make_sim
        with patch.multiple(terrain, enabled=True):
            m, robot, stage = sample("cuda:0")
            stage.mdp.acp = stage
            paper = stage.paper = PaperReward(stage, robot, XiLayout(robot,"cuda:0"))
            env = TrackingSim(make_sim(robot), 16, robot, m, stage.mdp, "cuda:0",
                              randomize=False, reset_noise=False, terrain_flat_split=True)
            original = paper.reward
            def checked(state, f, a, prev, prev2, initial, xi, measured, motor):
                raw = paper.torque(a, xi, *motor[:2])
                torch.testing.assert_close(raw.clamp(-paper.effort,paper.effort), motor[2], atol=.001, rtol=1e-4)
                return original(state, f, a, prev, prev2, initial, xi, measured=measured, motor=motor)
            paper.reward = checked
            a = torch.ones_like(env.a_prev) * 3
            out = env.step_core(a)
            self.assertGreater(out["support"].max(), 1.)
            env.step_core(a*.1)
            torch.testing.assert_close(env.a_prev2, a)
            env.reset_masked(env.all_env_ids % 2 == 0)
            self.assertEqual(env.a_prev2[::2].abs().sum(), 0)
            torch.testing.assert_close(env.a_prev2[1::2], a[1::2])
