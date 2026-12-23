import os
import unittest
from unittest.mock import patch

import torch

from partymimic import terrain
from partymimic.acp.paper_reward import PaperReward, surface_match
from partymimic.acp.stage1 import Stage1
from partymimic.dr import XiLayout
from test_acp import sample


class StageOneC(unittest.TestCase):
    def test_support_face(self):
        box = torch.tensor([[0., 0., .29, .8, .45, .29, torch.pi/2]])
        points = torch.tensor([[[[0., .6, .60]], [[.6, 0., .60]], [[0., 0., .46]],
                                [[1., 0., .02]], [[0., 0., .62]]]], requires_grad=True)
        height = torch.tensor([[.58, .58, .58, 0., .58]])
        def score(p):
            return surface_match(p, .02, box, height)
        s = score(points)
        torch.testing.assert_close(s[0, [0, 3]], torch.ones(2))
        self.assertLess(s[0, 1:3].max(), 1e-4)
        s.sum().backward()
        dz = torch.tensor([0., 0., .0001])
        fd = (score(points+dz)-score(points-dz))/.0002
        self.assertLess(points.grad[0, 4, 0, 2], 0.)
        torch.testing.assert_close(points.grad[..., 0, 2], fd, rtol=.002, atol=.001)

    @unittest.skipUnless(os.getenv("PM_ACP_TEST_DIR"), "needs V2 clips")
    def test_csi(self):
        m, robot, old = sample("cpu")
        stage = Stage1(robot, old.mdp, 32, csi_envs=16)
        ids = torch.arange(16)
        group = (ids >= 8).long()
        f, _ = stage.frames(ids, group)
        clip = m.clip_id[f]
        self.assertTrue(torch.equal(m.clip_has_terrain[clip], group.bool()))
        frac = (f-m.clip_start[clip])/(m.clip_len[clip]-1)
        torch.testing.assert_close(frac[stage.focus], torch.full((4,), .9), atol=.001, rtol=0)
        end = stage.milestone[clip].clone()
        end[12] += 1
        done = ids != 14
        term = (ids == 10) | (ids == 12)
        out = dict(f=end-1, done=done, term=term, support=torch.zeros(16,9))
        stage.observe(out)
        expected = torch.full((16,), .9)
        expected[[8,10,12]] = torch.tensor([.85,.95,.85])
        torch.testing.assert_close(stage.phase, expected)
        torch.testing.assert_close(stage.stats, torch.tensor([2.,3.]))
        for _ in range(20):
            stage.observe(out)
        torch.testing.assert_close(stage.phase[stage.focus], torch.tensor([0., .99, 0., .9]))
        f, _ = stage.frames(ids, group)
        self.assertEqual(f[8], m.clip_start[clip[8]])
        self.assertTrue((f + 32 <= m.clip_end[clip]).all())

    @unittest.skipUnless(torch.cuda.is_available() and os.getenv("PM_ACP_TEST_DIR"), "needs CUDA and V2 clips")
    @torch.no_grad()
    def test_upward_support(self):
        from partymimic.env import TrackingSim, make_sim
        with patch.multiple(terrain, enabled=True):
            m, robot, stage = sample("cuda:0")
            stage.mdp.acp = stage
            stage.paper = PaperReward(stage, robot, XiLayout(robot, "cuda:0"), label_weight=2.5, surface_only=True)
            env = TrackingSim(make_sim(robot), 16, robot, m, stage.mdp, "cuda:0",
                              randomize=False, reset_noise=False, terrain_flat_split=True)
            mid = torch.where(stage.labels.active[:, 4:6].any(-1))[0]
            frames = torch.cat((env.all_env_ids[:8], mid[::max(1,len(mid)//8)][:8]))
            env.reset(env.all_env_ids, frames)
            env.sim.data.qpos[:, 2] -= .025
            out = env.step_core((m.q[frames]-env.default_q)/env.alpha)
            self.assertEqual(env.support.mode, 2)
            self.assertGreater(out["support"][:8, :2].max(), 1.)
            self.assertGreater(out["support"][8:, 4:6].max(), 1.)
            self.assertTrue(torch.isfinite(out["r"]).all())
