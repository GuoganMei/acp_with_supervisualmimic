import shlex
import subprocess
import unittest
from pathlib import Path

import torch

from partymimic.acp.future_motion import FutureMotion
from partymimic.acp.stage1 import Tracker
from partymimic.rotations import mat_to_6d, quat_to_mat, rpy_to_mat


class FutureMotionTest(unittest.TestCase):
    def test_play_recovers_world_poses_and_velocities_from_predictions(self):
        actor = Tracker(command_dim=2)
        aux = FutureMotion(torch.linspace(-.5, .5, 27))
        xyz = torch.tensor([[2., -1., .6], [-.2, 1., .8]])
        angles = torch.tensor([[.2, -.4, 1.2], [-.3, .1, -.7]])
        yaw = rpy_to_mat(angles * torch.tensor([0., 0., 1.]))[:, None]
        local = rpy_to_mat(torch.tensor([[.3, -.25, .65], [-.1, .15, -.5]]))
        target = torch.randn(2, 69)
        target[:, 3:9] = mat_to_6d(local)
        with torch.no_grad():
            aux.readout.weight.zero_()
            aux.readout.bias.copy_(((target - aux.offset) * aux.scale).flatten())
        pose, speed = aux.predict(actor, torch.zeros(2, 527), (xyz, rpy_to_mat(angles)))
        rotation = yaw @ local
        self.assertEqual(pose.shape, (2, 2, 34))
        self.assertEqual(speed.shape, (2, 2, 33))
        torch.testing.assert_close(pose[..., :3], xyz[:, None] + (yaw @ target[:, :3, None]).squeeze(-1))
        torch.testing.assert_close(quat_to_mat(pose[..., 3:7]), rotation)
        torch.testing.assert_close(pose[..., 7:], target[:, 15:42].expand(2, -1, -1))
        torch.testing.assert_close(speed[..., :3], (rotation @ target[:, 9:12, None]).squeeze(-1))
        torch.testing.assert_close(speed[..., 3:6], target[:, 12:15].expand(2, -1, -1))
        torch.testing.assert_close(speed[..., 6:], 10 * target[:, 42:].expand(2, -1, -1))

    def test_supervision_only_reaches_hidden_layers_and_readout(self):
        actor = Tracker(command_dim=2)
        rng = torch.random.get_rng_state()
        aux = FutureMotion(torch.zeros(27))
        torch.testing.assert_close(torch.random.get_rng_state(), rng)
        contact = torch.randn(8, 527, requires_grad=True)
        goal = torch.randn(8, 690, requires_grad=True)
        loss, stats = aux(actor, contact, goal)
        loss.backward()
        self.assertFalse(stats.requires_grad)
        self.assertIsNone(contact.grad)
        self.assertIsNone(goal.grad)
        for p in actor.net[-1].parameters():
            self.assertIsNone(p.grad)
        for p in [*actor.net[:-1].parameters(), *aux.parameters()]:
            self.assertTrue(p.grad.isfinite().all() and p.grad.norm() > 0)
        self.assertFalse(any("readout" in k for k in actor.state_dict()))

    def test_only_fifth_and_tenth_reference_frames_and_correct_units(self):
        actor = Tracker(command_dim=2)
        q0 = torch.linspace(-.5, .5, 27)
        aux = FutureMotion(q0)
        with torch.no_grad():
            aux.readout.weight.zero_()
            aux.readout.bias.zero_()
        contact = torch.zeros(3, 527)
        reference = torch.randn(3, 10, 69)
        reference[:, 4::5] = aux.offset
        goal = reference.flatten(1)
        self.assertEqual(aux(actor, contact, goal)[0], 0.)
        reference[:, 4, 15:42] += .2
        reference[:, 9, 42:] = .3  # PartyMimic joint goal stores 0.1 * rad/s
        loss, stats = aux(actor, contact, goal)
        self.assertGreater(loss, 0.)
        torch.testing.assert_close(stats[1:], torch.tensor([.02, 4.5]))
        reference[:, 4, 0] = 1.
        self.assertGreater(aux(actor, contact, goal)[0], loss)

    def test_same_training_except_for_auxiliary_loss(self):
        def settings(suffix):
            path = Path(__file__).resolve().parents[1] / "configs/dlc" / f"t3_acp_stage1_goal_xy_single{suffix}.sh"
            out = subprocess.check_output(["bash", str(path), "--dry-run"], text=True)
            return shlex.split(out.splitlines()[-1])[2:], next(
                line for line in path.read_text().splitlines() if line.startswith("export MOTION_INDEX_SHA256="))
        base, data = settings("")
        future, other = settings("_future")
        self.assertEqual(data, other)
        i = future.index("--acp_future_weight")
        self.assertEqual(future[i+1], "0.1")
        self.assertEqual(base, future[:i]+future[i+2:])
        self.assertFalse({"--acp_dual_encoder", "--acp_v5", "--acp_svm_goal", "--init", "--resume"} & set(base))
        for key, value in (("hist", "5"), ("acp_latent_weight", "0"), ("acp_command", "goal_xy"),
                           ("acp_terrain_goal", "final"), ("iterations", "16000"), ("num_envs", "4096")):
            self.assertEqual(base[base.index("--"+key)+1], value)
