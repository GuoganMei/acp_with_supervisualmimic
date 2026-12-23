"""D435/command encoder jointly optimized with the privileged motion tracker."""

import torch
from torch import nn

from .d435 import DEFAULT_RESOLUTION, HEIGHT, RESOLUTIONS, WIDTH, pixel_rays
from .networks import mlp, run_mlp
from .velocity import JointVelocityPolicy, VelocityActor


class DepthEncoder(nn.Module):
    def __init__(self, resolution=DEFAULT_RESOLUTION):
        super().__init__()
        self.resolution = resolution
        self.height, self.width = RESOLUTIONS[resolution]
        self.bins = (self.width + 3) // 4
        self.bottom = round(self.height / 9)
        self.edge = round(self.bins / 4)
        self.register_buffer("rays", pixel_rays(resolution), persistent=False)
        self.net = mlp(HEIGHT * (WIDTH // 4) * 2, [256, 128], 128)
        if resolution != DEFAULT_RESOLUTION:
            # Match the initialization of the later MLP layers and critic exactly across B and C.
            # Only the input matrix changes size. Leave the CPU RNG at B's position.
            with torch.random.fork_rng(devices=[]):
                self.net[0] = nn.Linear(self.height * self.bins * 2, 256)
        # At initialization the new policy exactly reproduces the supplied flat controller.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, depth, gravity):
        # Deproject the delayed image with capture-time IMU gravity. No root height,
        # world coordinates or ground truth terrain. Pool columns, preserving every row.
        vertical = -gravity @ self.rays.T
        h = (vertical * depth.flatten(1)).view(-1, self.height, self.width)
        if self.width == 87:
            # Split 87 real columns into 22 symmetric four-column bins. Share the
            # central pixel between the two middle bins, never discard edge rays.
            h = torch.cat((h[:, :, :44], h[:, :, 43:]), 2)
        h = h.view(-1, self.height, self.bins, 4).mean(-1)
        relative = h - h[:, -self.bottom :, self.edge : -self.edge].mean(
            (1, 2), keepdim=True
        )
        pixels = torch.cat((h + 0.88, relative), -1).clamp(-0.5, 0.7) * 5.0
        return run_mlp(self.net, pixels.flatten(1))


class DepthCNN(nn.Module):
    def __init__(self, resolution="87x58", zero_terrain=False):
        super().__init__()
        self.zero_terrain = zero_terrain
        self.resolution = resolution
        height, width = RESOLUTIONS[resolution]
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 5, 2, 2),
            nn.ELU(),
            nn.Conv2d(16, 32, 3, 2, 1),
            nn.ELU(),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.ELU(),
            nn.Flatten(),
            nn.Linear(64 * ((height + 7) // 8) * ((width + 7) // 8), 128),
            nn.ELU(),
        )

    def forward(self, depth, gravity):
        if self.zero_terrain:
            # Bypass normalization. Keep the depth input in the exported ONNX signature.
            pixels = torch.nan_to_num(depth) * 0.0
        else:
            pixels = (depth - 0.3) / 2.7 - 0.5
        return run_mlp(self.net, pixels[:, None].contiguous(memory_format=torch.channels_last))


def install_cnn(model, hist, hidden, resolution, command_dim=3):
    model.vision = DepthCNN(resolution, model.depth_zero_terrain)
    model.velocity_enc.command = nn.Identity()
    model.velocity_enc.head = mlp(128 + command_dim + 87 * hist, list(hidden), 32)


def visual_latent(encoder, history, command, features):
    if isinstance(encoder.command, nn.Identity):
        return torch.tanh(
            run_mlp(encoder.head, torch.cat((features, command, history), -1))
        )
    embed = run_mlp(encoder.command, command) + features
    return torch.tanh(run_mlp(encoder.head, torch.cat((embed, history), -1)))


def load_flat_teacher(path, device, hist):
    """Keep a frozen actor outside the policy, optimizer, EMA and deployment state."""
    with torch.random.fork_rng(devices=[]):
        teacher = VelocityActor.load(path)
    if teacher.hist != hist:
        raise ValueError(
            "Flat teacher and depth policy must use the same history length"
        )
    return teacher.to(device).requires_grad_(False)


def flat_distillation(teacher, obs_hist, command, flat, action):
    """Only the first visual action from a flat replay start gets a teacher target."""
    with torch.no_grad():
        h = teacher.obs_norm(obs_hist).flatten(1)
        z = teacher.velocity_enc(h, command)
        target = run_mlp(teacher.dec, torch.cat((z, h), -1))
    return ((action - target).square().mean(-1) * flat).mean()


def terrain_commands(command, clip_id, clip_has_terrain):
    """Label the entire episode, including the approach and landing."""
    mode = clip_has_terrain[clip_id].to(command.dtype)
    return torch.cat((command, mode[:, None]), dim=1)


def extend_command(encoder):
    # Keep the three original columns and RNG stream unchanged.
    layer = encoder.command[0]
    layer.weight = nn.Parameter(torch.nn.functional.pad(layer.weight.detach(), (0, 1)))
    layer.in_features = 4


class JointDepthPolicy(JointVelocityPolicy):
    def __init__(
        self,
        *args,
        depth_resolution=DEFAULT_RESOLUTION,
        depth_terrain_cmd=False,
        depth_cnn=False,
        depth_zero_terrain=False,
        depth_goal_xy=False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.depth_terrain_cmd = depth_terrain_cmd
        if depth_terrain_cmd:
            extend_command(self.velocity_enc)
        self.depth_cnn = depth_cnn
        self.depth_zero_terrain = depth_zero_terrain
        if not depth_cnn:
            self.vision = DepthEncoder(depth_resolution)

        else:
            install_cnn(
                self, self.hist, kwargs.get("enc_hidden", (2048, 1024, 512, 256)), depth_resolution,
                command_dim=2 if depth_goal_xy else 3,
            )

    def visual(
        self, obs_hist, tracker_z, command, depth, *, collect=False, align=False
    ):
        # env[:N/2] is flat, env[N/2:] is stairs. Alternate roles WITHIN each group.
        # Imagination instead draws random starts and assigns roles by batch half.
        n = obs_hist.shape[0] // 2
        visual = slice(1, None, 2) if collect else slice(n, None)
        history = self.obs_norm(obs_hist).flatten(1)
        features = self.vision(depth, obs_hist[visual, -2, 57:60].detach())
        h, cmd = history[visual], command[visual]
        z = visual_latent(self.velocity_enc, h, cmd, features)
        if collect:
            latent = torch.stack((tracker_z, z), dim=1).flatten(0, 1)
        else:
            latent = torch.cat((tracker_z[:n], z), dim=0)
        action = run_mlp(self.dec, torch.cat((latent, history), -1))
        mse = None
        if align:
            z_aux = visual_latent(self.velocity_enc, h.detach(), cmd.detach(), features)
            mse = (z_aux - tracker_z[n:].detach()).square().mean()
        return action, mse


class DepthActor(VelocityActor):
    def __init__(
        self,
        hist,
        dec_hidden,
        depth_resolution=DEFAULT_RESOLUTION,
        depth_terrain_cmd=False,
        depth_cnn=False,
        enc_hidden=(2048, 1024, 512, 256),
        depth_zero_terrain=False,
        depth_goal_xy=False,
    ):
        super().__init__(hist, dec_hidden)
        self.depth_goal_xy = depth_goal_xy
        self.depth_terrain_cmd = depth_terrain_cmd
        if depth_terrain_cmd:
            extend_command(self.velocity_enc)
        self.depth_cnn = depth_cnn
        self.depth_zero_terrain = depth_zero_terrain
        if not depth_cnn:
            self.vision = DepthEncoder(depth_resolution)

        else:
            install_cnn(self, hist, enc_hidden, depth_resolution, command_dim=2 if depth_goal_xy else 3)

    def forward(self, proprio_history, velocity_command, depth_m):
        features = self.vision(depth_m, proprio_history[:, -2, 57:60])
        history = self.obs_norm(proprio_history).flatten(1)
        z = visual_latent(self.velocity_enc, history, velocity_command, features)
        return self.dec(torch.cat((z, history), -1))

    @classmethod
    def from_checkpoint(cls, ck):
        args = ck.get("args", {})
        if (
            not args.get("depth")
            or args.get("robot") != "t3_27dof"
            or args.get("pi_ref_skip")
            or args.get("hist", 0) < 2
        ):
            raise ValueError("Expected a T3 --depth checkpoint")
        actor = cls(
            args["hist"],
            [int(n) for n in args["dec_hidden"].split(",")],
            args.get("depth_resolution", DEFAULT_RESOLUTION),
            args.get("depth_terrain_cmd", False),
            args.get("depth_cnn", False),
            [int(n) for n in args.get("enc_hidden", "2048,1024,512,256").split(",")],
            depth_zero_terrain=args.get("depth_zero_terrain", False),
            depth_goal_xy=args.get("depth_goal_xy", False),
        )
        actor.load_state_dict({k: ck["pi"][k] for k in actor.state_dict()})
        actor.iteration = int(ck.get("iteration", 0))
        return actor.eval()


def warm_start(pi, wm, flat, terrain):
    if flat:
        ck = torch.load(flat, weights_only=True, map_location="cpu")
        if (
            not ck["args"].get("velocity")
            or ck["args"].get("depth")
            or ck["args"]["robot"] != "t3_27dof"
        ):
            raise ValueError(
                "Expected an original T3 flat velocity training checkpoint"
            )
        if pi.depth_terrain_cmd:
            key = "velocity_enc.command.0.weight"
            ck["pi"][key] = torch.nn.functional.pad(ck["pi"][key], (0, 1))
        missing, extra = pi.load_state_dict(ck["pi"], strict=False)
        if extra or set(missing) != {
            k for k in pi.state_dict() if k.startswith("vision.")
        }:
            raise ValueError(
                "Incompatible flat policy, need the tracker and shared decoder"
            )
        print(f"Loaded flat actor and tracker from {flat}", flush=True)
    if terrain:
        ck = torch.load(terrain, weights_only=True, map_location="cpu")
        if not ck["args"].get("terrain") or ck["args"]["robot"] != "t3_27dof":
            raise ValueError("Expected a T3 terrain world model")
        wm.load_state_dict(ck["wm"])
        print(f"Loaded terrain world model from {terrain}", flush=True)
