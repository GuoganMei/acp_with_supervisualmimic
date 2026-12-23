"""Mixed single-box and ascending-flight tests, including padded terrain slots."""

import unittest

import torch

from partymimic.probes import TerrainProbe, closest_box, surface
from partymimic.robot import get_robot
from partymimic.sampling import TerrainFlatPools
from partymimic.terrain import PARK
from partymimic.visual_camera import VisualCamera, camera_state


def scene():
    boxes = torch.tensor(PARK).repeat(3, 16, 1)
    boxes[1, 0] = torch.tensor([1.6, 0, 0.29, 0.4575, 0.8, 0.29, 0.3])
    for i in range(7):
        boxes[2, i] = torch.tensor(
            [0.7 + 0.3 * i, 0, 0.075 * (i + 1), 0.15, 1.5, 0.075 * (i + 1), 0.0]
        )
    return boxes


class MixedTerrainTests(unittest.TestCase):
    def test_pools(self):
        groups = torch.tensor([2, 0, 1, 2, 1, 0])
        pools = TerrainFlatPools(groups != 0, 64, bin_stairs=groups == 2)
        ids = torch.randperm(64)
        for _ in range(10):
            bins = pools.sample(pools.normalize(torch.rand(6)), ids)
            self.assertTrue(torch.equal(groups[bins], pools.env_group[ids]))
        for slot in (0, 1):
            self.assertEqual(
                torch.bincount(pools.env_group[slot::2]).tolist(), [16, 8, 8]
            )

    def test_independent_probes(self):
        boxes = scene()
        pts = (
            torch.tensor([[[0.7, 0.0, 0.17], [2.5, 0.0, 1.08]]])
            .repeat(3, 1, 1)
            .requires_grad_()
        )
        dist, normal = surface(pts, closest_box(pts, boxes))
        torch.testing.assert_close(dist[0], pts[0, :, 2])
        torch.testing.assert_close(dist[2], torch.tensor([0.02, 0.03]))
        torch.testing.assert_close(dist[1], surface(pts[1:2], boxes[1:2, 0])[0][0])
        dist.sum().backward()
        torch.testing.assert_close(pts.grad, normal)

    def check_camera(self, device):
        robot = get_robot("t3_27dof")
        probe = TerrainProbe(robot, device, box_count=7)
        cam = VisualCamera(probe, device)
        boxes = scene().to(device)
        p = torch.tensor([[1.0, 0.0, 1.2]] * 3, device=device)
        r = torch.eye(3, device=device).repeat(3, 1, 1)
        q = torch.tensor([robot.default_joint_pos_list()] * 3, device=device)
        history = camera_state(p, r, q)[:, None].expand(-1, 5, -1)
        observed = cam.read_calibrated(history, boxes.flatten(1), None)
        torch.testing.assert_close(observed, cam.exposure(p, r, q, boxes[:, :7]))
        self.assertGreater((observed[2] - observed[0]).abs().max().item(), 0.1)
        p.requires_grad_()
        q.requires_grad_()
        z = probe((p, r, None, None, q), boxes.flatten(1))
        z.square().sum().backward()
        self.assertTrue(q.grad.isfinite().all() and p.grad.isfinite().all())
        self.assertGreater(q.grad[2].norm().item(), 0)
        return observed.cpu()

    def test_multistep_camera(self):
        cpu = self.check_camera("cpu")
        if torch.cuda.is_available():
            torch.testing.assert_close(
                cpu, self.check_camera("cuda"), rtol=0.001, atol=0.002
            )
