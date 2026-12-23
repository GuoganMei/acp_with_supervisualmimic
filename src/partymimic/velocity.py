"""Flat-ground T3 joint training and its reference-free deployment network."""

import torch
from torch import nn

from .networks import Policy, RunningNorm, mlp, run_mlp


class VelocityEncoder(nn.Module):
    """Embed a single (forward, left, yaw rate) command alongside the normalized history."""

    def __init__(self, history_dim: int, latent_dim: int):
        super().__init__()
        self.command = mlp(3, [64], 128)
        self.head = mlp(128 + history_dim, [1024, 512, 256], latent_dim)

    def forward(self, history, command):
        embed = run_mlp(self.command, command)
        return torch.tanh(run_mlp(self.head, torch.cat((embed, history), -1)))


class JointVelocityPolicy(Policy):
    """The first half tracks privileged goals, the second acts on velocity. Both train the decoder."""

    def __init__(self, obs_dim, goal_dim, act_dim, hist=10, **kwargs):
        super().__init__(obs_dim, goal_dim, act_dim, hist=hist, **kwargs)
        if (
            self.ref_off is not None
            or self.kp2q is not None
            or self.xattn
            or self.obs_err
            or obs_dim != 3 * act_dim + 6
        ):
            raise ValueError("Velocity policy requires proprioception only, MLP and no reference skip")
        self.velocity_enc = VelocityEncoder(hist * obs_dim, self.enc[-1].out_features)

    def mixed(self, obs_hist, tracker_z, command, *, align=False):
        """Use only the command slots' own anchors for alignment. No gradient leaks through imagined history."""
        n = obs_hist.shape[0] // 2
        history = self.obs_norm(obs_hist).flatten(1)
        z = self.velocity_enc(history[n:], command[n:])
        latent = torch.cat((tracker_z[:n], z), dim=0)
        action = run_mlp(self.dec, torch.cat((latent, history), -1))
        mse = None
        if align:
            z_aux = self.velocity_enc(history[n:].detach(), command[n:].detach())
            mse = (z_aux - tracker_z[n:].detach()).square().mean()
        return action, mse


class VelocityActor(nn.Module):
    """Deployment subset. No reference encoder, trajectory, clock, phase, world model or critic."""

    def __init__(self, hist, dec_hidden):
        super().__init__()
        self.hist = hist
        self.obs_norm = RunningNorm(87)
        self.velocity_enc = VelocityEncoder(hist * 87, 32)
        self.dec = mlp(32 + hist * 87, dec_hidden, 27)

    def forward(self, proprio_history, velocity_command):
        history = self.obs_norm(proprio_history).flatten(1)
        z = self.velocity_enc(history, velocity_command)
        return self.dec(torch.cat((z, history), -1))

    @classmethod
    def load(cls, path):
        return cls.from_checkpoint(torch.load(path, map_location="cpu", weights_only=True))

    @classmethod
    def from_checkpoint(cls, ck):
        args = ck.get("args", {})
        if (
            args.get("robot") != "t3_27dof"
            or not args.get("velocity")
            or args.get("depth")
            or args.get("pi_ref_skip")
            or args.get("obs_err", "none") != "none"
            or args.get("interface", "joint") != "joint"
        ):
            raise ValueError("Expected a T3 --velocity checkpoint without reference inputs")
        actor = cls(args["hist"], [int(n) for n in args["dec_hidden"].split(",")])
        actor.load_state_dict(
            {k: v for k, v in ck["pi"].items() if k.startswith(("obs_norm.", "dec.", "velocity_enc."))}
        )
        return actor.eval()
