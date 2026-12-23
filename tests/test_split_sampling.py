from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from partymimic.env import TrackingSim
from partymimic.sampling import TerrainFlatPools
from partymimic import terrain


class SplitSamplingTests(unittest.TestCase):
    def make_sim(self, device="cpu", split=True):
        sim = TrackingSim.__new__(TrackingSim)
        sim.device = device
        sim.uniform_bin_ids = None
        sim.N = 8
        sim.all_env_ids = torch.arange(8, device=device)
        group = torch.tensor([False, False, True, True, True, True], device=device)
        sim.reset_pools = TerrainFlatPools(group, sim.N) if split else None
        sim.motion = SimpleNamespace(num_bins=6, bin_start=torch.arange(6, device=device) * 100,
                                     bin_clip=torch.arange(6, device=device),
                                     clip_end=torch.arange(6, device=device) * 100 + 99)
        sim.bin_G = torch.tensor([0., 10., -1000., 0., 3., 8.], device=device)
        sim.G_max = 10.
        sim.bin_w_avg = torch.ones(6, device=device) / 6
        sim.div_p = torch.tensor([.01, .01, .8, .06, .06, .06], device=device)
        sim.bin_fail = torch.tensor([0., 0., 1., 0., 0., 0.], device=device)
        sim.bin_prev = torch.arange(6, device=device)
        sim.fail_reset = .3
        sim.alloc, sim.alloc_lambda, sim.alloc_last = None, 0., False
        return sim

    def test_uniform_global(self):
        sim = self.make_sim(split=False)
        sim.uniform_bin_ids = torch.tensor([0, 1, 3, 4, 5])
        sim.bin_w_avg.fill_(float("nan"))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1234)
            frames, bins = sim.sample_frames(100000, gate=torch.tensor(True))
        counts = bins.bincount(minlength=6)
        self.assertEqual(counts[2].item(), 0)
        self.assertTrue(((counts[sim.uniform_bin_ids] - 20000).abs() < 750).all())
        self.assertTrue(((frames >= bins * 100) & (frames < bins * 100 + 50)).all())

    def test_explicit_terrain_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "terrain.json").write_text(json.dumps({"flat": [], "stairs": [[0, 0, .1, 1, 1, .1, 0]]}))
            boxes, mask = terrain.load(tmp, ["stairs", "flat"], "cpu")
            self.assertEqual(mask.tolist(), [True, False])
            self.assertEqual(boxes.shape, (2, terrain.BOXES, terrain.BOX))
            self.assertTrue(torch.equal(boxes[1, 0], torch.tensor(terrain.PARK)))

    def test_conditional_components_and_empty_failure_fallback(self):
        sim = self.make_sim()
        pools = sim.reset_pools
        soft = pools.softmax(-25 * sim.bin_G / sim.G_max)
        self.assertTrue(torch.isfinite(soft).all())
        floor = pools.normalize(sim.div_p)
        fail = pools.normalize(sim.bin_fail, floor)
        for idx in pools.indices:
            self.assertAlmostEqual(float(soft[idx].sum()), 1., places=6)
            self.assertAlmostEqual(float(floor[idx].sum()), 1., places=6)
            self.assertAlmostEqual(float(fail[idx].sum()), 1., places=6)
        torch.testing.assert_close(fail[:2], floor[:2])
        self.assertEqual(float(fail[2]), 1.)

    def test_repeated_and_subset_resets_never_cross_pools(self):
        sim = self.make_sim()
        for ids in (sim.all_env_ids, torch.tensor([7, 1, 4]), torch.tensor([2]), torch.tensor([6, 5, 4])):
            for _ in range(30):
                frames, bins = sim.sample_frames(len(ids), env_ids=ids)
                self.assertTrue(torch.equal(sim.reset_pools.bin_group[bins], sim.reset_pools.env_group[ids]))
                self.assertTrue((frames >= sim.motion.bin_start[bins]).all())
                self.assertTrue((frames < sim.motion.clip_end[bins]).all())

    def test_soma_environment_counts(self):
        for n in (2048, 1024, 614, 1434):
            sim = self.make_sim()
            terrain_mask = torch.arange(6) >= 2
            soma = torch.arange(6) < (2 if n == 2048 else 1)
            sim.reset_pools = TerrainFlatPools(terrain_mask, 4096, soma, n)
            for ids in (torch.randperm(4096), torch.tensor([4095, n, 0, n-1, 2048])):
                _, bins = sim.sample_frames(len(ids), env_ids=ids)
                torch.testing.assert_close(soma[bins], ids < n)
                torch.testing.assert_close(terrain_mask[bins], ids >= 2048)

    def test_masked_sampling_gate(self):
        sim = self.make_sim()
        ids = sim.all_env_ids
        sim.sample_frames(len(ids), env_ids=ids)
        old = sim.bin_w_avg.clone()
        sim.sample_frames(len(ids), gate=torch.tensor(False), env_ids=ids)
        torch.testing.assert_close(old, sim.bin_w_avg, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available() and os.environ.get("PM_SPLIT_TEST_MOTION_DIR"),
                         "requires CUDA and PM_SPLIT_TEST_MOTION_DIR")
    @torch.no_grad()
    def test_simulator_subset_and_masked_resets(self):
        from partymimic.dr import XiLayout
        from partymimic.env import make_sim
        from partymimic.kinematics import Kinematics
        from partymimic.mdp import MDP
        from partymimic.motion import MotionLib, load_npz
        from partymimic.robot import get_robot

        path = Path(os.environ["PM_SPLIT_TEST_MOTION_DIR"])
        metadata = json.loads((path / "terrain.json").read_text())
        names = [next(n for n, boxes in metadata.items() if bool(boxes) == flag) for flag in (False, True)]
        previous = terrain.enabled
        terrain.enabled = True
        try:
            robot = get_robot("t3_27dof")
            kin = Kinematics(robot, "cuda:0")
            motion = MotionLib([str(path / (n + ".npz")) for n in names], kin, "cuda:0", load_npz)
            motion.set_terrain(str(path))
            layout = XiLayout(robot, "cuda:0")
            q0 = torch.tensor(robot.default_joint_pos_list(), device="cuda:0")
            mdp = MDP(kin, motion, q0, layout.dim, robot.sensing)
            env = TrackingSim(make_sim(robot), 8, robot, motion, mdp, "cuda:0", reset_noise=False,
                              randomize=False, fail_reset=.3, div_k=2, terrain_flat_split=True)
            ids = torch.arange(8, device="cuda:0")
            for masked in (False, True):
                for _ in range(3):
                    mask = torch.tensor([False, True, False, True, True, False, True, False], device="cuda:0")
                    f0, q0_sim = env.f.clone(), env.sim.data.qpos.clone()
                    if masked:
                        env.reset_masked(mask)
                    else:
                        env.reset(ids[mask])
                    torch.testing.assert_close(env.f[~mask], f0[~mask], rtol=0, atol=0)
                    torch.testing.assert_close(env.sim.data.qpos[~mask], q0_sim[~mask], rtol=0, atol=0)
                    actual = motion.clip_has_terrain[motion.clip_id[env.f]].long()
                    self.assertTrue(torch.equal(actual, env.reset_pools.env_group))
                    boxes = motion.terrain_boxes[motion.clip_id[env.f]]
                    torch.testing.assert_close(env.sim.model.geom_size[:, env.terrain_geom], boxes[..., 3:6])
                    torch.testing.assert_close(env.sim.data.mocap_pos[:, env.terrain_mocap], boxes[..., :3])
        finally:
            terrain.enabled = previous

    def test_invalid_pools(self):
        for group, n in (([False, True], 3), ([False, False], 8), ([True, True], 8)):
            with self.assertRaises(ValueError):
                TerrainFlatPools(torch.tensor(group), n)

    def test_legacy_sampling_still_works_without_ids(self):
        sim = self.make_sim(split=False)
        frames, bins = sim.sample_frames(32)
        self.assertEqual(len(frames), 32)
        self.assertTrue((bins >= 0).all() and (bins < 6).all())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for graph replay")
    def test_cuda_graph_replay_and_probability_updates(self):
        sim = self.make_sim("cuda:0")
        ids = sim.all_env_ids
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                sim.sample_frames(len(ids), env_ids=ids)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        gate = torch.ones((), dtype=torch.bool, device="cuda:0")
        with torch.cuda.graph(graph):
            frames, bins = sim.sample_frames(len(ids), gate=gate, env_ids=ids)
        for i in range(10):
            sim.bin_G.uniform_(-1000, 1000)
            sim.bin_fail.zero_() if i % 2 else sim.bin_fail.uniform_()
            graph.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(sim.reset_pools.bin_group[bins], sim.reset_pools.env_group))
            self.assertTrue((frames < sim.motion.clip_end[bins]).all())


if __name__ == "__main__":
    unittest.main()
