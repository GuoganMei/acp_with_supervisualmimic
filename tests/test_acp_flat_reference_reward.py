"""Check physical and imagined Stage 2 contact rewards on interleaved terrain clips."""
import os
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from partymimic.acp.post_reward import PostReward
from partymimic.acp.stage1 import Stage1
from partymimic.dr import XiLayout
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP
from partymimic.motion import MotionLib
from partymimic.robot import get_robot


class FlatReward(unittest.TestCase):
    @unittest.skipUnless(os.getenv("PM_ACP_FOUR_DIR"), "needs four terrain clips")
    def test_handover(self):
        path = Path(os.environ["PM_ACP_FOUR_DIR"])
        robot = get_robot("t3_27dof")
        kin = Kinematics(robot, "cpu")
        clips = [str(next(path.glob(pattern))) for pattern in
                 ("stairs_up*.npz","mm__xy*.npz","sit_walk_turn.npz","box58*.npz")]
        m = MotionLib(clips, kin, "cpu", robot.load_motion)
        m.set_terrain(str(path))
        mdp = MDP(kin, m, torch.tensor(robot.default_joint_pos_list(), device="cpu"),
                  XiLayout(robot, "cpu").dim, robot.sensing, proprio_only=True)
        task = Stage1(robot, mdp, 32, post_envs=16)
        task.variant, task.goals = "l_body", None
        layout = SimpleNamespace(slices={})
        base = PostReward(task, robot, layout)
        task.args = SimpleNamespace(acp_flat_reference_reward=True)
        new = PostReward(task, robot, layout)
        f = (m.clip_start + 15).repeat(2)
        flat = ~m.clip_has_terrain[m.clip_id[f]]
        self.assertEqual(flat.sum().item(), 2)
        ref = m.ref_state(f)
        state = tuple((v + (.02 if i != 1 else 0.)).detach().requires_grad_() for i,v in enumerate(ref))
        a = torch.zeros_like(state[4])
        xi = a.new_zeros(len(f), 28)
        task.plan_world = a.new_ones(len(f), 9, 4)
        task.eta_obs = torch.tensor(.87)
        def score(reward, eta, imagine):
            task.eta_rew = torch.tensor(eta)
            args = (state, f, a, a, a, ref, xi)
            if imagine:
                return reward.imagination(*args, task.plan_world, None, None, a[:,:18])[0]
            return reward.reward(*args, measured=a[:,:9], motor=(state[4],state[5],a))
        for imagine in (False,True):
            oracle = score(base, 0., imagine)
            for eta in (0., .5, 1.):
                expected = torch.where(flat, oracle, score(base, eta, imagine))
                actual = score(new, eta, imagine)
                torch.testing.assert_close(actual, expected)
                if eta:
                    self.assertFalse(torch.allclose(oracle[~flat], actual[~flat]))
                    self.assertFalse(torch.allclose(score(base, eta, imagine)[flat], actual[flat]))
                if imagine:
                    gradients = [torch.autograd.grad(v.sum(), state, retain_graph=True) for v in (expected, actual)]
                    for g, h in zip(*gradients):
                        self.assertTrue(h.isfinite().all())
                        torch.testing.assert_close(g,h)
                self.assertAlmostEqual(task.eta_obs.item(), .87)
