import argparse
import unittest
from types import SimpleNamespace
import torch
from partymimic.acp.options import add_options, validate
from partymimic.acp.post import ReferenceReplay
from partymimic.acp.planner import Planner, INPUT
from partymimic.acp.hindsight import DRAIN


class ReferenceSupervision(unittest.TestCase):
    def test_options(self):
        parser = argparse.ArgumentParser()
        add_options(parser)
        for extra, expected in [([], "reference"), (["--acp_planner_supervision", "hindsight"], "hindsight")]:
            args = parser.parse_args(["--acp_stage", "2", *extra])
            vars(args).update(acp=True, acp_v5=True, acp_paper_reward=True, init="parent", hist=10,
                              goal_frames=10, num_envs=16, act_lag="0,2", pi_chunks=1, pi_batch=16,
                              enc_hidden="2048,1024,512,256", dec_hidden="2048,1024,512,256",
                              acp_episode_csi=False, acp_dual_encoder=False, acp_hybrid_reward=False,
                              acp_surface_support=False, acp_svm_goal=False, acp_v5_ref_contacts=False,
                              resume=False, pi_ema=0, contact_reward=0)
            validate(parser, args)
            self.assertEqual(args.acp_planner_supervision, expected)
        args = parser.parse_args(["--acp_stage", "3", "--acp_planner_supervision", "reference"])
        with self.assertRaises(SystemExit):
            validate(parser, args)

    def test_pairs(self):
        for mixed in (False, True):
            n = 3 if mixed else 4
            replay = ReferenceReplay(n, INPUT, "cpu", 0, 4)
            frames = torch.arange(4)
            pos = torch.tensor([[1., 2., 1.]]).repeat(4, 1)
            rot = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]).expand(4, 3, 3)
            xyz = pos[:, None].repeat(1, 9, 1)
            xyz[:, 0, 1] += frames * .1
            xyz[:, 1, 0] += .6
            valid = torch.zeros(4, 9, dtype=torch.bool)
            valid[:, :2] = True
            labels = SimpleNamespace(targets=lambda f: (xyz[f], valid[f]))
            features = torch.zeros(4, INPUT, requires_grad=True)
            for i in range(DRAIN + 1):
                replay.record(features + frames[:, None], (pos, rot), labels, frames, mixed)
                replay.commit()
            self.assertEqual(len(replay), n * DRAIN)
            x, y, mask = replay.sample(64)
            self.assertFalse(x.requires_grad)
            self.assertTrue(mask[:, 0].all() and not mask[:, 1:].any())
            self.assertTrue((x[:, 0] >= int(mixed)).all())
            torch.testing.assert_close(y[:, 0, 0], x[:, 0] * .1)
            self.assertFalse(y[:, 1:].any())
            planner = Planner()
            sum(planner.loss(x, y, mask)).backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in planner.parameters()))
            self.assertIsNone(features.grad)

    def test_flat_reference_isolation(self):
        from partymimic.acp.post import FlatReferenceReplay
        pool = FlatReferenceReplay("cpu", flat_envs=4, mixed=False, stage=2, seed=3,
                                   kinds=4, input_dim=2, per_kind=2)
        features = torch.arange(8).float()[:,None].expand(-1,2)
        xyz = torch.zeros(8,9,3)
        xyz[:,0,0] = .125
        labels = SimpleNamespace(targets=lambda f: (xyz[f], torch.ones(len(f),9,dtype=torch.bool)))
        pool.record_flat(features,(torch.zeros(8,3),torch.eye(3).repeat(8,1,1)),labels,torch.arange(8),False)
        pool.flat.commit()
        x,y,v = pool.sample(40)
        self.assertTrue((x < 4).all() and (y[:,0,0] == .125).all())
        data = torch.zeros_like(pool.samples[:4])
        data[:,:,0] = torch.arange(4)[:,None] + 10
        data[:,:,2] = .25
        data[:,:,-9] = 1
        pool.add(data,torch.tensor([[10,k,0] for k in range(4)]),torch.ones(4,dtype=torch.bool))
        self.assertEqual(pool.accepted.tolist(),[0,1,1,1])
        x,y,v = pool.sample(4096)
        flat = x[:,0] < 4
        self.assertEqual(flat.sum().item(),1024)
        self.assertTrue((x[~flat,0] >= 11).all())
        self.assertTrue((y[flat,0,0] == .125).all() and (y[~flat,0,0] == .25).all())
        self.assertEqual(pool.terrain_draws,3072)
