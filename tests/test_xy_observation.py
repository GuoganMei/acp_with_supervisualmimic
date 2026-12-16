import unittest
from types import SimpleNamespace

import torch

from partymimic.mdp import MDP, obs_dim, obs_err_dim, obs_scale
from partymimic.sensing import ObsPipeline, SensingCfg, obs_noise


class XYObservationTest(unittest.TestCase):
    def test_heading_and_history(self):
        # Same world displacement at yaw 0 and +90 degrees. Heights are irrelevant.
        mdp = object.__new__(MDP)
        mdp.default_q = torch.zeros(27)
        mdp.interface, mdp.obs_err = "joint", "xy"
        p = torch.tensor([[[7., 9., 4.], [-2., 0., 2.]]], requires_grad=True)
        R = torch.stack([torch.eye(3), torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])])[None]
        f = torch.tensor([[1, 0]])
        mdp.motion = SimpleNamespace(root_p=torch.tensor([[-1., 2., -7.], [8., 11., 9.]]), root_R=R[0])
        q = torch.zeros(1, 2, 27)
        state = (p, R, p * 0, p * 0, q, q)
        xi = torch.zeros(1, 2, 28)
        obs = mdp.obs(state, q, xi, f)
        torch.testing.assert_close(obs[..., -2:], torch.tensor([[[1., 2.], [2., -1.]]]))
        obs[..., -2:].sum().backward()
        torch.testing.assert_close(p.grad, torch.tensor([[[-1., -1., 0.], [1., -1., 0.]]]))
        pipe = object.__new__(ObsPipeline)
        pipe.cfg, pipe.mdp = SensingCfg(), mdp
        pipe.layout = SimpleNamespace(get=lambda x, key: x[..., 1:28])
        torch.testing.assert_close(pipe.raw_obs({}, state, q, xi, f), obs)
        mdp.obs_err = "none"
        torch.testing.assert_close(mdp.obs(state, q, xi, f), obs[..., :93])

    def test_dimensions(self):
        self.assertEqual(obs_dim(27), 93)
        self.assertEqual(obs_dim(27, "joint", "xy"), 95)
        self.assertEqual(obs_err_dim("joint", "xy"), 0)  # retain all history
        self.assertEqual(obs_scale(27, "joint", "xy").numel(), 95)
        noise = obs_noise(SensingCfg(), 27, "joint", "xy")
        self.assertEqual(noise.numel(), 95)
        self.assertFalse(noise[-2:].any())
