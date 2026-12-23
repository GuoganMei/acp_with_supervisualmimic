"""Hip50 projection, command labels, visual branch isolation and deployment parity."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from partymimic.d435 import D435, FAR, HEIGHT, NEAR, OFFSET, PITCH, WIDTH, pixel_rays
from partymimic.depth import (
    DepthActor,
    JointDepthPolicy,
    flat_distillation,
    load_flat_teacher,
    terrain_commands,
    warm_start,
)
from partymimic.terrain import PARK
from partymimic.velocity import VelocityActor
from tools.data.t3_depth_stairs import stair_command


class TestDepth(unittest.TestCase):
    def test_projection_and_occlusion(self):
        sensor = D435()
        p = torch.tensor([[0.0, 0.0, 0.8]], requires_grad=True)
        R = torch.eye(3)[None]
        boxes = torch.tensor(PARK).repeat(1, 16, 1)
        flat = sensor.render(p, R, boxes)
        self.assertFalse(flat.requires_grad)
        axis = torch.tensor([np.cos(PITCH), 0.0, -np.sin(PITCH)], dtype=torch.float)
        torch.testing.assert_close(pixel_rays() @ axis, torch.ones(HEIGHT * WIDTH))
        hits = torch.tensor(OFFSET) + p.detach() + flat.view(-1, 1) * pixel_rays()
        torch.testing.assert_close(hits[:, 2], torch.zeros(len(hits)))
        self.assertGreater(hits[0, 1], hits[WIDTH - 1, 1])
        self.assertGreater(hits[0, 0], hits[-1, 0])
        boxes[0, 0] = torch.tensor([1.2, 0.0, 0.1, 0.5, 2.0, 0.1, 0.0])
        image = sensor.render(p, R, boxes)
        self.assertGreater((flat - image).max(), 0.1)
        self.assertTrue((image <= flat).all())
        self.assertTrue((image >= NEAR).all() and (image <= FAR).all())
        points = p.detach() + torch.tensor(OFFSET) + sensor.rays * image.view(-1, 1)
        self.assertTrue(((points[:, 0] - 0.7).abs() < 1e-5).any())
        self.assertTrue(((points[:, 2] - 0.2).abs() < 1e-5).any())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA")
    def test_gpu_parity(self):
        from partymimic.rotations import quat_to_mat

        torch.manual_seed(17)
        boxes = torch.tensor(PARK).repeat(24, 16, 1)
        boxes[:, 0] = torch.tensor([1.2, 0.0, 0.1, 0.5, 1.8, 0.1, 0.1])
        boxes[:, 1] = torch.tensor([2.2, 0.0, 0.3, 0.5, 1.8, 0.3, -0.2])
        p = torch.randn(24, 3) * 0.12
        p[:, 2] += 0.85
        q = torch.randn(24, 4) * 0.1
        q[:, 0] = 1
        R = quat_to_mat(torch.nn.functional.normalize(q))
        for resolution in ("32x18", "87x58"):
            expected = D435(resolution=resolution).render(p, R, boxes)
            camera = D435("cuda", resolution)
            inputs = [v.cuda() for v in (p, R, boxes)]
            camera.render(*inputs)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = camera.render(*inputs)
            graph.replay()
            torch.testing.assert_close(expected, out.cpu(), atol=3e-5, rtol=1e-4)

    def test_dense_is_a_native_image(self):
        camera = D435(resolution="87x58")
        self.assertEqual(camera.shape, (58, 87))
        self.assertEqual(len(torch.unique(camera.rays, dim=0)), 5046)
        axis = torch.tensor([np.cos(PITCH), 0.0, -np.sin(PITCH)], dtype=torch.float32)
        torch.testing.assert_close(camera.rays @ axis, torch.ones(5046))
        # B and C still start with the same flat outputs, matching decoder and RNG stream.
        torch.manual_seed(42)
        sparse = DepthActor(3, [32])
        tail = torch.rand(8)
        torch.manual_seed(42)
        dense = DepthActor(3, [32], "87x58")
        torch.testing.assert_close(torch.rand(8), tail)
        obs = torch.randn(4, 3, 87)
        obs[:, -2, 57:60] = torch.tensor([0.0, 0.0, -1.0])
        cmd = torch.randn(4, 3)
        depth = torch.ones(4, 58, 87)
        torch.testing.assert_close(
            sparse(obs, cmd, torch.ones(4, 18, 32)), dense(obs, cmd, depth)
        )
        self.assertEqual(dense.vision.net[0].in_features, 58 * 22 * 2)
        torch.nn.init.normal_(dense.vision.net[-1].weight, std=0.05)
        # Each row and both edge columns must influence the encoder.
        z = (
            (0.86 / -(camera.rays @ torch.tensor([0.0, 0.0, 1.0])))
            .view(1, 58, 87)
            .requires_grad_()
        )
        dense.vision(z, obs[:1, -2, 57:60]).sum().backward()
        self.assertTrue(torch.all(z.grad.abs() > 0))
        args = {
            "robot": "t3_27dof",
            "depth": True,
            "hist": 3,
            "dec_hidden": "32",
            "depth_resolution": "87x58",
        }
        deployed = DepthActor.from_checkpoint({"args": args, "pi": dense.state_dict()})
        torch.testing.assert_close(dense(obs, cmd, depth), deployed(obs, cmd, depth))

    def test_forward_label(self):
        t = np.arange(126) / 50
        pos = np.column_stack((0.05 * np.sin(12 * t), -0.73 * t, 0.8 + 0.2 * t))
        boxes = [[0, -0.3, 0.1, 0.6, 0.15, 0.1, 0], [0, -1, 0.2, 0.6, 0.55, 0.2, 0]]
        cmd = stair_command(pos, boxes[::-1])
        np.testing.assert_allclose(cmd[:, 0], 0.73)
        self.assertFalse(cmd[:, 1:].any())
        with self.assertRaises(ValueError):
            stair_command(pos[::-1], boxes)

    def test_terrain_command(self):
        from partymimic.velocity import JointVelocityPolicy

        kw = {"hist": 3, "enc_hidden": [32], "dec_hidden": [64]}
        base = JointVelocityPolicy(87, 69, 27, **kw)
        pi = JointDepthPolicy(87, 69, 27, depth_terrain_cmd=True, **kw)
        args = {"robot": "t3_27dof", "velocity": True, "hist": 3, "dec_hidden": "64"}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "flat.pt"
            torch.save({"args": args, "pi": base.state_dict()}, path)
            warm_start(pi, None, path, None)
        cmd = torch.randn(8, 3)
        ids = torch.tensor([1, 0, 1, 0, 0, 1, 0, 1])
        mode = terrain_commands(cmd, ids, torch.tensor([False, True]))
        torch.testing.assert_close(mode[:, 3], ids.float())
        obs = torch.randn(8, 3, 87)
        z = torch.randn(8, 32)
        im = torch.rand(4, HEIGHT, WIDTH)
        a, _ = pi.visual(obs, z, mode, im)
        torch.testing.assert_close(a, base.mixed(obs, z, cmd)[0])
        a[4:].square().mean().backward()
        self.assertGreater(pi.velocity_enc.command[0].weight.grad[:, 3].abs().sum(), 0)
        with torch.no_grad():
            pi.velocity_enc.command[0].weight[:, 3].fill_(0.5)
        args.update(depth=True, depth_terrain_cmd=True)
        actor = DepthActor.from_checkpoint({"args": args, "pi": pi.state_dict()})
        for collect, rows in [(True, slice(1, None, 2)), (False, slice(4, None))]:
            a, _ = pi.visual(obs, z[::2] if collect else z, mode, im, collect=collect)
            torch.testing.assert_close(a[rows], actor(obs[rows], mode[rows], im))

    def test_shared_decoder(self):
        torch.manual_seed(13)
        pi = JointDepthPolicy(87, 69, 27, hist=3, enc_hidden=[32], dec_hidden=[64])
        obs = torch.randn(8, 3, 87, requires_grad=True)
        cmd = torch.randn(8, 3, requires_grad=True)
        goal = torch.randn(8, 69, requires_grad=True)
        depth = torch.rand(4, HEIGHT, WIDTH) + 0.6
        z = pi.encode(goal)
        act, loss = pi.visual(obs, z, cmd, depth, align=True)
        torch.testing.assert_close(act, pi.mixed(obs, z, cmd)[0])
        loss.backward()
        self.assertFalse(
            any(
                x.grad is not None
                for x in (obs, cmd, goal, *pi.enc.parameters(), *pi.dec.parameters())
            )
        )
        self.assertGreater(pi.vision.net[-1].weight.grad.abs().sum(), 0)
        torch.nn.init.normal_(pi.vision.net[-1].weight, std=0.05)
        args = {
            "robot": "t3_27dof",
            "depth": True,
            "velocity": True,
            "hist": 3,
            "dec_hidden": "64",
        }
        ck = {"args": args, "pi": pi.state_dict()}
        with self.assertRaises(ValueError):
            VelocityActor.from_checkpoint(ck)
        actor = DepthActor.from_checkpoint(ck)
        with torch.no_grad():
            for collect, rows in [(True, slice(1, None, 2)), (False, slice(4, None))]:
                tracker = z[::2] if collect else z
                a, _ = pi.visual(obs, tracker, cmd, depth, collect=collect)
                direct = actor(obs[rows], cmd[rows], depth)
                torch.testing.assert_close(a[rows], direct)
                self.assertGreater(
                    (direct - actor(obs[rows], cmd[rows], depth + 0.1)).abs().max(),
                    1e-6,
                )
            z[4:] = torch.nan
            torch.testing.assert_close(pi.visual(obs, z, cmd, depth)[0][4:], direct)
            self.assertFalse(hasattr(actor, "enc"))

    def test_teacher_only_supervises_visual_flat_starts(self):
        source = VelocityActor(3, [32])
        args = {"robot": "t3_27dof", "hist": 3, "dec_hidden": "32", "velocity": True}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "flat.pt"
            torch.save({"args": args, "pi": source.state_dict()}, path)
            rng = torch.get_rng_state()
            teacher = load_flat_teacher(path, "cpu", 3)
            torch.testing.assert_close(torch.get_rng_state(), rng)
            self.assertFalse(teacher.training)
            self.assertFalse(any(p.requires_grad for p in teacher.parameters()))
            with self.assertRaises(ValueError):
                load_flat_teacher(path, "cpu", 4)
        obs = torch.randn(4, 3, 87, requires_grad=True)
        cmd = torch.randn(4, 3, requires_grad=True)
        flat = torch.tensor([False, True, True, False])
        act = (source(obs, cmd).detach() + 1).requires_grad_(True)
        loss = flat_distillation(teacher, obs, cmd, flat, act)
        self.assertAlmostEqual(loss.item(), 0.5)
        loss.backward()
        self.assertIsNone(obs.grad)
        self.assertIsNone(cmd.grad)
        self.assertTrue((act.grad[flat] > 0).all())
        self.assertTrue((act.grad[~flat] == 0).all())
        no_flat = flat_distillation(teacher, obs, cmd, flat & False, act)
        self.assertEqual(no_flat.item(), 0)


if __name__ == "__main__":
    unittest.main()
