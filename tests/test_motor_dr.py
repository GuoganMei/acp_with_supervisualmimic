from __future__ import annotations

import dataclasses
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from partymimic.dr import XiLayout, with_motor_dr
from partymimic.mirror import Mirror
from partymimic.robot import get_robot


class MotorDRTests(unittest.TestCase):
    def test_profile_and_mirrored_physical_parameters(self):
        robot = with_motor_dr(get_robot('t3_27dof'))
        self.assertTrue(robot.dr.armature_startup)
        self.assertEqual(robot.dr.armature_range, (.8, 1.2))
        ranges = {i: (kp, kd) for ids, kp, kd in robot.dr.pd_gain_scale for i in ids}
        for i, n in enumerate(robot.joint_names):
            expected = (.9, 1.1) if any(s in n for s in ('shoulder', 'elbow', 'wrist')) else (.8, 1.2)
            self.assertEqual(ranges[i], (expected, expected))
        layout = XiLayout(robot, 'cpu')
        self.assertEqual(layout.dim, 112)
        mirror = Mirror(robot, layout.slices, 'cpu')
        xi = torch.randn(5, layout.dim)
        mirrored = mirror.xi(xi)
        for key in ('kp', 'kd', 'armature'):
            sl = layout.slices[key]
            torch.testing.assert_close(mirrored[:, sl], xi[:, sl][:, mirror.perm])
        torch.testing.assert_close(mirror.xi(mirrored), xi)

    def test_replay_masks_after_push_without_dropping_clean_transition(self):
        from partymimic.buffer import ReplayBuffer
        buffer = ReplayBuffer(8, 1, 'cpu', 27, 112)
        for t in range(4):
            tr = {k: torch.zeros_like(v[0]) for k, v in buffer.data.items()}
            tr['cut'][:] = t == 1
            tr['s'][:] = t
            buffer.add(tr)
        torch.manual_seed(3)
        out = buffer.sample_windows(1, 4)
        self.assertEqual(out['mask'].tolist(), [[1., 1., 0., 0.]])
        self.assertEqual(out['s'][0, :, 0].tolist(), [0., 1., 2., 3.])

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    @torch.no_grad()
    def test_actual_model_masked_graph_reset_armature_and_push(self):
        import warp as wp
        from mjlab.sim.sim_data import TorchArray
        from partymimic import terrain
        from partymimic.env import TrackingSim, make_sim
        from partymimic.kinematics import Kinematics
        from partymimic.mdp import MDP
        from partymimic.motion import MotionLib

        previous = terrain.enabled
        terrain.enabled = True
        try:
            robot = with_motor_dr(get_robot('t3_27dof'))
            push_velocity = (.5, .5, .2, .52, .52, .78)
            robot = dataclasses.replace(robot, dr=dataclasses.replace(robot.dr, push_interval_s=(.04, .06),
                push_velocity=push_velocity, wrist_payload=2.))
            with tempfile.TemporaryDirectory() as folder:
                frames = 100
                for name in ('flat', 'stairs'):
                    np.savez(Path(folder, name+'.npz'), fps=np.array([50.]),
                        joint_pos=np.tile(robot.default_joint_pos_list(), (frames, 1)),
                        body_pos_w=np.tile([0., 0., .9], (frames, 1, 1)),
                        body_quat_w=np.tile([1., 0., 0., 0.], (frames, 1, 1)))
                Path(folder, 'terrain.json').write_text(json.dumps({'flat': [], 'stairs': [[2., 0., .1, .3, 1., .1, 0.]]}))
                dev = 'cuda:0'
                kin = Kinematics(robot, dev)
                motion = MotionLib.from_dir(folder, robot, kin, dev)
                motion.set_terrain(folder)
                layout = XiLayout(robot, dev)
                mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), layout.dim)
                env = TrackingSim(make_sim(robot), 8, robot, motion, mdp, dev,
                    reset_noise=False, div_k=2, terrain_flat_split=True)
                rand, sim = env.randomizer, env.sim
                arm = sim.model.dof_armature[:, rand.dof_ids].clone()
                armature_scale = arm / sim.get_default_field('dof_armature')[rand.dof_ids]
                self.assertTrue(((armature_scale >= .8 - 1e-6) & (armature_scale <= 1.2 + 1e-6)).all())
                torch.testing.assert_close(env.xi[:, layout.slices['armature']], armature_scale)
                mask = torch.tensor([True, False, True, False, False, True, False, True], device=dev)
                before = env.xi.clone()
                env.reset(torch.arange(8, device=dev)[mask])
                torch.testing.assert_close(env.xi[~mask], before[~mask], rtol=0, atol=0)
                self.assertFalse(torch.equal(env.xi[mask, layout.slices['kp']], before[mask, layout.slices['kp']]))
                setitem, sim.use_cuda_graph = TorchArray.__setitem__, False
                TorchArray.__setitem__ = lambda self, idx, value: self._tensor.__setitem__(idx, value)
                try:
                    def reset_push():
                        env.reset_masked(mask)
                        env.push_timer.fill_(0.)
                        env._push(torch.zeros(8, dtype=torch.bool, device=dev))
                    for _ in range(3):
                        reset_push()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        ws = wp.stream_from_torch(torch.cuda.current_stream())
                        with wp.ScopedStream(ws, sync_enter=False, sync_exit=False):
                            wp.capture_begin(stream=ws, external=True)
                            try:
                                reset_push()
                            finally:
                                warp_graph = wp.capture_end(stream=ws)
                    for _ in range(5):
                        before = env.xi.clone()
                        graph.replay()
                        torch.cuda.synchronize()
                        torch.testing.assert_close(env.xi[~mask], before[~mask], rtol=0, atol=0)
                        torch.testing.assert_close(sim.model.dof_armature[:, rand.dof_ids], arm, rtol=0, atol=0)
                        gains = sim.model.actuator_gainprm[:, rand.pd_ctrl_ids, 0]
                        biases = sim.model.actuator_biasprm[:, rand.pd_ctrl_ids]
                        kp = gains/sim.get_default_field('actuator_gainprm')[rand.pd_ctrl_ids, 0]
                        kd = biases[:, :, 2]/sim.get_default_field('actuator_biasprm')[rand.pd_ctrl_ids, 2]
                        torch.testing.assert_close(kp, env.xi[:, layout.slices['kp']])
                        torch.testing.assert_close(kd, env.xi[:, layout.slices['kd']])
                        torch.testing.assert_close(biases[:, :, 1], -gains)
                        self.assertTrue((kp >= rand.kp_ranges[:, 0]).all() and (kp <= rand.kp_ranges[:, 1]).all())
                        self.assertTrue((kd >= rand.kd_ranges[:, 0]).all() and (kd <= rand.kd_ranges[:, 1]).all())
                        self.assertFalse(torch.equal(kp, kd))
                        self.assertTrue(torch.equal(motion.clip_has_terrain[motion.clip_id[env.f]].long(), env.reset_pools.env_group))
                        self.assertTrue(torch.isfinite(sim.data.qvel).all())
                    env.push_timer.fill_(0.)
                    velocity = sim.data.qvel.clone()
                    done = torch.ones(8, dtype=torch.bool, device=dev)
                    done[0] = False
                    due = env._push(done)
                    self.assertEqual(due.tolist(), [True, False, False, False, False, False, False, False])
                    delta = sim.data.qvel - velocity
                    root_delta = delta[0, env.robot.indexing.free_joint_v_adr]
                    self.assertTrue((root_delta.abs() <= torch.tensor(push_velocity, device=dev) + 1e-6).all())
                    self.assertTrue((root_delta[2:] != 0).all())
                    self.assertTrue((delta[0, rand.dof_ids] == 0).all())
                    self.assertTrue((delta[1:] == 0).all())
                finally:
                    TorchArray.__setitem__, sim.use_cuda_graph = setitem, True
        finally:
            terrain.enabled = previous


if __name__ == '__main__':
    unittest.main()
