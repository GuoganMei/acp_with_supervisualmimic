"""Auxiliary motion supervision and optional visualization for the Stage 1 contact tracker."""

import torch
from torch import nn
from torch.nn import functional as F

from ..networks import run_mlp
from ..rotations import mat_to_6d, mat_to_quat, mv3, yaw_mat


class FutureMotion(nn.Module):
    """Predict 100/200 ms kinematics from the last shared ELU, without a reference encoder."""

    def __init__(self, default_q):
        super().__init__()
        # Creating a diagnostic readout must not change any baseline initialization or sampling.
        with torch.random.fork_rng(devices=[]):
            self.readout = nn.Linear(128, 2 * 69, device="cpu")
        identity = mat_to_6d(torch.eye(3))
        offset = torch.cat((torch.zeros(3), identity, torch.zeros(6), default_q.detach().cpu(), torch.zeros(27)))
        self.register_buffer("offset", offset, persistent=False)
        # MotionLib already scales qdot by 0.1. Scale root speeds to a similar magnitude.
        scale = torch.ones(69)
        scale[9:12] = .5
        scale[12:15] = .2
        self.register_buffer("scale", scale, persistent=False)

    def normalized_prediction(self, tracker, contact):
        hidden = run_mlp(tracker.net[:-1], contact.detach())
        return self.readout(hidden).reshape(-1, 2, 69)

    @torch.no_grad()
    def predict(self, tracker, contact, state):
        """Decode the two predictions for visualization in the current simulated yaw frame.

        Return MuJoCo qpos / qvel. Translation and linear velocity are in world
        coordinates, root angular velocity is local, and joint velocities use rad/s.
        """
        raw = self.normalized_prediction(tracker, contact) / self.scale + self.offset
        heading = yaw_mat(state[1])[:, None]
        root = state[0][:, None] + mv3(heading, raw[..., :3])
        # mat_to_6d flattens two columns in row-major order. Orthonormalize them
        # before converting to a quaternion. Never feed this pose into physics.
        a, b = raw[..., 3:9].reshape(*raw.shape[:2], 3, 2).unbind(-1)
        x = F.normalize(a, dim=-1)
        z = F.normalize(torch.linalg.cross(x, b), dim=-1)
        local = torch.stack((x, torch.linalg.cross(z, x), z), dim=-1)
        valid = (x.norm(dim=-1) > .99) & (z.norm(dim=-1) > .99)
        rotation = heading @ torch.where(valid[..., None, None], local, torch.eye(3, device=raw.device))
        pose = torch.cat((root, mat_to_quat(rotation), raw[..., 15:42]), dim=-1)
        speed = torch.cat((mv3(rotation, raw[..., 9:12]), raw[..., 12:15], raw[..., 42:] * 10), dim=-1)
        return pose, speed

    def forward(self, tracker, contact, goal):
        # Only a replay start is supervised. No gradient into the rollout, reference
        # data, world model, critic, or the tracker's final action projection.
        prediction = self.normalized_prediction(tracker, contact)
        # Use exactly the critic's frame-aligned, clip-bounded joint targets.
        reference = goal.detach().reshape(-1, 10, 69)[:, 4::5]
        target = (reference - self.offset) * self.scale
        loss = F.smooth_l1_loss(prediction, target, beta=.25)
        error = (prediction.detach() - target).square().mean((0, 1))
        metrics = torch.stack((loss.detach(), error[15:42].mean(), 100 * error[42:].mean()))
        return loss, metrics
