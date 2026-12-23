"""Checks for the independent single-obstacle CNN recipe."""

import json
import tempfile
import unittest
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from partymimic.depth import DepthActor, JointDepthPolicy
from partymimic.probes import TerrainProbe, surface
from partymimic.robot import get_robot
from partymimic.rotations import rpy_to_mat
from partymimic.visual_camera import VisualCamera, delayed
from tools.export_velocity import export


class TestDepthCNN(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = get_robot("t3_27dof")
        cls.probe = TerrainProbe(cls.robot, "cpu")

    def test_t3_geometry(self):
        m = mj.MjModel.from_xml_path(self.robot.mjcf_path)
        d = mj.MjData(m)
        indices = [
            i
            for i in range(m.ngeom)
            if m.geom(i).name.endswith("_collision")
            and m.geom_bodyid[i] != m.jnt_bodyid[0]
        ]
        q = torch.randn(3, 27) * 0.3
        ends = self.probe.capsules(q).numpy()
        for i, row in enumerate(q):
            d.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
            d.qpos[7:] = row
            mj.mj_forward(m, d)
            axis = d.geom_xmat[indices, 2::3] * m.geom_size[indices, 1:2]
            expected = d.geom_xpos[indices, None, :] + np.stack([axis, -axis], axis=1)
            np.testing.assert_allclose(ends[i], expected, atol=1e-6)
        self.assertEqual(self.probe.dim, 216)

    def test_nearest_surface_and_gradients(self):
        box = torch.tensor([[0.0, 0.0, 0.29, 0.8, 0.4575, 0.29, np.pi / 2]])
        points = torch.tensor(
            [[[0.5575, 0.0, 0.3], [0.0, 0.0, 0.55], [1.0, 1.0, 0.12]]],
            requires_grad=True,
        )
        dist, normal = surface(points, box)
        torch.testing.assert_close(dist, torch.tensor([[0.1, -0.03, 0.12]]))
        torch.testing.assert_close(
            normal, torch.tensor([[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]])
        )
        dist.sum().backward()
        torch.testing.assert_close(points.grad, normal)
        p = torch.tensor([[0.65, 0.0, 0.85]], requires_grad=True)
        r = torch.eye(3)[None].requires_grad_()
        q = torch.tensor([self.robot.default_joint_pos_list()], requires_grad=True)
        features = self.probe((p, r, None, None, q), box)
        features.square().sum().backward()
        for t in (q, p, r):
            self.assertTrue(t.grad.isfinite().all() and t.grad.norm() > 0)
        self.assertLessEqual(float(features.detach().abs().max()), 1.00001)

    def test_lag(self):
        history = torch.arange(10).view(2, 5, 1)
        self.assertEqual(delayed(history, torch.tensor([3, 4])).tolist(), [[1], [5]])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_camera(self):
        p = torch.tensor([[0.35, 0.0, 0.85], [0.85, 0.4, 1.0]])
        r = rpy_to_mat(torch.tensor([[0.0, 0.0, 0.2], [0.25, -0.2, 0.1]]))
        q = torch.tensor([self.robot.default_joint_pos_list()] * 2)
        box = torch.tensor([[[1.5, 0, 0.29, 0.4575, 0.8, 0.29, 0.3]]] * 2)
        cpu = VisualCamera(self.probe)
        gpu = VisualCamera(TerrainProbe(self.robot, "cuda"), "cuda")
        image = cpu.exposure(p, r, q, box)
        clean = gpu.exposure(p.cuda(), r.cuda(), q.cuda(), box.cuda())
        torch.testing.assert_close(clean.cpu(), image, atol=0.001, rtol=0.0001)
        noisy = gpu.exposure(
            p.cuda(), r.cuda(), q.cuda(), box.cuda(), torch.zeros(2, 7, device="cuda")
        )
        self.assertTrue(noisy.isfinite().all() and not torch.equal(noisy, clean))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_camera_rollout_reuse(self):
        cam = VisualCamera(TerrainProbe(self.robot, "cuda"), "cuda")
        jitter = torch.rand(4, 7, device="cuda") * 2 - 1
        calibration = cam.calibration(jitter)
        xi = torch.zeros(4, 16 * 7, device="cuda")
        xi[:, :7] = torch.tensor([1.2, 0, 0.29, 0.4575, 0.8, 0.29, 0], device="cuda")
        for _ in range(3):
            history = torch.randn(4, 5, 39, device="cuda") * 0.2
            history[..., 2] += 0.85
            history[..., 3:12] = rpy_to_mat(history[..., 3:6]).flatten(-2)
            state = torch.cuda.get_rng_state()
            expected = cam.read(history, xi, jitter)
            after = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(state)
            actual = cam.read_calibrated(history, xi, calibration)
            self.assertTrue(torch.equal(actual, expected))
            self.assertTrue(torch.equal(torch.cuda.get_rng_state(), after))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_depth_artifacts_match_reference(self):
        import torch.nn.functional as F

        from partymimic.d435_cuda import depth_artifacts

        cam = VisualCamera(TerrainProbe(self.robot, "cuda"), "cuda")
        image = torch.rand(7, 58, 87, device="cuda") * 2.7 + 0.3
        gradient = torch.rand_like(image) * 1.2
        chance = torch.rand_like(image)
        delta = torch.randint(
            -1, 2, (2, *image.shape), device="cuda", dtype=torch.int32
        )
        blobs = torch.randn_like(image)
        swap = cam.inner & (gradient > 1) & (chance < 0.9)
        spread = F.max_pool2d(swap[:, None].float(), 3, 1, 1)[:, 0] > 0
        idx = (cam.y + delta[0]) % 58 * 87 + (cam.x + delta[1]) % 87
        shifted = torch.where(
            spread, image.flatten(1).gather(1, idx.flatten(1)).view_as(image), image
        )
        bg = F.max_pool2d(shifted[:, None], 3, 1, 1)[:, 0] > 2.5
        drop = cam.inner & (gradient > 0.6) & bg & (chance < 0.7)
        drop |= (blobs < -1.8273432) & (shifted < 2.0) & (shifted > 0.2)
        expected = torch.where(drop, cam.far, shifted)
        actual = depth_artifacts(image, gradient, chance, delta, blobs, cam.far)
        self.assertTrue(torch.equal(actual, expected))

    def test_zero_terrain_inputs(self):
        from unittest.mock import patch
        from partymimic import terrain

        with patch.multiple(terrain, enabled=True, zero_terrain=True, probe=self.probe,
                            SCAN_DIM=self.probe.dim):
            xi = torch.randn(3, 2, 9 + terrain.XI_DIM)
            features = terrain.with_scan(None, xi)
            self.assertEqual(features.shape, (3, 2, 9 + 216))
            torch.testing.assert_close(features[..., :9], xi[..., :9])
            self.assertFalse(features[..., 9:].count_nonzero())

        actor = DepthActor(10, [64], "48x32", depth_cnn=True, enc_hidden=[64], depth_zero_terrain=True)
        images = []
        actor.vision.net[0].register_forward_pre_hook(lambda _, x: images.append(x[0]))
        h, cmd = torch.randn(2, 10, 87), torch.randn(2, 3)
        image = torch.randn(2, 32, 48)
        image[0, 0, :3] = torch.tensor([float("nan"), float("inf"), -float("inf")])
        action = actor(h, cmd, image)
        torch.testing.assert_close(action, actor(h, cmd, torch.zeros_like(image)), rtol=0, atol=0)
        self.assertFalse(torch.stack(images).count_nonzero())
        self.assertFalse(torch.equal(action, actor(h, -cmd, image)))

    def test_visual_parity_and_export(self):
        for resolution, shape in [("87x58", (58, 87)), ("48x32", (32, 48))]:
            with self.subTest(resolution=resolution):
                self._check_export(resolution, shape)
        self._check_export("48x32", (32, 48), zero=True)

    def _check_export(self, resolution, shape, zero=False):
        from motion_matching.depth_policy import DepthStep

        pi = JointDepthPolicy(
            87,
            690,
            27,
            hist=10,
            enc_hidden=[64, 32],
            dec_hidden=[64, 32],
            depth_resolution=resolution,
            depth_cnn=True,
            depth_zero_terrain=zero,
        )
        args = {
            "robot": "t3_27dof",
            "hist": 10,
            "enc_hidden": "64,32",
            "dec_hidden": "64,32",
            "depth": True,
            "depth_resolution": resolution,
            "depth_cnn": True,
            "velocity": True,
        }
        if zero:
            args["depth_zero_terrain"] = True
        ck = {"args": args, "pi": pi.state_dict(), "iteration": 7}
        h, cmd, z = torch.randn(4, 10, 87), torch.randn(4, 3), torch.randn(4, 32)
        depth = torch.rand(2, *shape) + 0.4
        act, loss = pi.visual(h, z, cmd, depth, align=True)
        (act.square().mean() + loss).backward()
        self.assertEqual(pi.vision.net[0].weight.grad.norm().item() == 0, zero)
        actor = DepthActor.from_checkpoint(ck)
        torch.testing.assert_close(act[2:], actor(h[2:], cmd[2:], depth))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "input.pt"
            torch.save(ck, path)
            out = Path(td) / "export.pt"
            export(path, out, depth=True)
            if zero:
                self.assertFalse(json.loads(out.with_suffix(".json").read_text())["camera"]["enabled"])
                step = DepthStep(out)
                self.assertTrue(step.actor.depth_zero_terrain)
                step._infer(h[:1], cmd[:1], np.eye(3))
                self.assertFalse(step.image.count_nonzero())
                self.assertEqual(len(step.scan_points()[0]), 0)
                return
            self.assertEqual(
                json.loads(out.with_suffix(".json").read_text())["camera"][
                    "delay_steps"
                ],
                [3, 4],
            )
            step = DepthStep(out)
            self.assertEqual(step.sensor.shape, shape)
            step.set_terrain((((2.0, 0.0, 0.29), (0.4575, 5.0, 0.29)),))
            for i in range(9):
                step.data.qpos[0] = i / 10
                step._infer(h[:1], cmd[:1], np.eye(3))
                x = float(step._capture[0][0] - step.sensor.offset[0])
                self.assertIn(round(x * 10), [max(0, i - 3), max(0, i - 4)])
            step.reset()
            self.assertFalse(step.exposures)
