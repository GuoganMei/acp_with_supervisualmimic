"""D changes only the imitation component of the release reward."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from partymimic.acp import post_reward
from partymimic.motion import CONTROL_DT
from partymimic.robot import get_robot
from test_acp import sample


@unittest.skipUnless(os.getenv("PM_ACP_TEST_DIR"), "needs ACP clips")
class Stage2D(unittest.TestCase):
    def test_l_reward_replacement(self):
        m, _, stage = sample("cpu")
        stage.variant = "l_body"
        reward = post_reward.PostReward(stage, get_robot("t3_27dof"), SimpleNamespace(slices={}))
        teacher = reward.l_mimic
        f = torch.linspace(0, m.num_frames - 1, 12).long()
        ref = m.ref_state(f)
        s = tuple((x + (.02 if i != 1 else 0.)).detach().requires_grad_() for i, x in enumerate(ref))
        a = torch.zeros_like(s[4])
        xi = a.new_zeros(len(f), 28)
        plan = a.new_ones(len(f), 9, 4)
        args = (s, f, a, a, a, ref, xi, plan, None, None)
        terms = teacher.terms(s, f, a, a, a, measured=teacher.active[f]*2.)
        keys = ("body_pos", "body_ori", "body_linvel", "body_angvel", "root_pos", "root_ori", "joint_pos")
        expected = sum(terms[k] for k in keys) * CONTROL_DT
        original = post_reward.weighted_terms

        def without_mimic(*args):
            terms = original(*args)
            for key in post_reward.MIMIC:
                terms[key] = torch.zeros_like(terms[key])
            return terms

        for eta in (0., .5, 1.):
            stage.eta_rew = eta
            for kwargs in (dict(prediction=a[:, :18]), dict(measured=a[:, :9], motor=(s[4], s[5], a))):
                actual = reward.compute(*args, **kwargs)
                with patch.object(reward, "l_mimic", None), patch.object(post_reward, "weighted_terms", without_mimic):
                    other = reward.compute(*args, **kwargs)
                torch.testing.assert_close(actual - other, expected)
        grads = torch.autograd.grad(actual.sum(), s)
        self.assertTrue(all(torch.isfinite(x).all() for x in grads))
        self.assertGreater(grads[4].abs().sum().item(), 0.)
