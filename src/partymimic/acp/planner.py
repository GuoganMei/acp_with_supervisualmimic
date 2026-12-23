"""ACP Tables S3/S5. The deployed interface has no animation or terrain-class input."""
import torch
from torch import nn
from torch.nn import functional as F

from ..networks import RunningNorm, mlp
from ..rotations import yaw_mat
from ..terrain import top
from .commands import width

HISTORY = 5 * 87
CELLS = 17 * 11
FORWARD_ROWS = 8
COMMAND = 3
COMMAND_SLICE = slice(HISTORY, HISTORY + COMMAND)
INPUT = HISTORY + COMMAND + CELLS
BODY = 9


def scan_grid(forward=False):
    x, y = torch.arange(-8, 9 + (FORWARD_ROWS if forward else 0)), torch.arange(-5, 6)
    return torch.stack(torch.meshgrid(x, y, indexing="ij"), -1).float() * .1


def scan(state, boxes, grid):
    """Root-relative z, x-major point cloud in the gravity-aligned yaw frame."""
    p, rot = state[:2]
    xy = p[:, None, :2] + grid.reshape(-1, 2) @ yaw_mat(rot)[:, :2, :2].transpose(1, 2)
    obstacles = boxes[:, None] if boxes.ndim == 2 else boxes
    return top(obstacles, xy[..., 0], xy[..., 1]) - p[:, 2:3]


def reference_targets(state, points, valid):
    local = (points - state[0][:, None]) @ yaw_mat(state[1])
    valid = valid & (local[..., 0].abs() <= .8) & (local[..., 1].abs() <= .5)
    return torch.where(valid[..., None], local, 0.), valid


def reference_plan(state, points, valid):
    return reference_targets(state, points, valid)[0]


def choose_plan(predicted, reference, probability, draw):
    """Eq. 3. Exactly one draw per environment and control tick, shared by all 27 values."""
    return torch.where((draw < probability)[:, None, None], predicted, reference)


def schedules(iteration, obs_start, reward_start, duration):
    if not 0 <= obs_start < reward_start or duration <= 0:
        raise ValueError("Expected 0 <= obs_start < reward_start and a positive annealing duration")
    return tuple(min(1., max(0., (iteration - start) / duration)) for start in (obs_start, reward_start))


class Planner(nn.Module):
    def __init__(self, command_dim=COMMAND, *, forward_view=False):
        super().__init__()
        self.command_dim = command_dim
        self.forward_view = forward_view
        self.register_buffer("xy", scan_grid(forward_view).reshape(-1, 2))
        self.point = nn.Sequential(nn.Linear(3, 16), nn.ELU())
        self.conv = nn.Sequential(nn.Conv2d(1, 16, 5, padding=2), nn.ELU(),
                                  nn.Conv2d(16, 48, 5, padding=2), nn.ELU())
        self.project = nn.Linear(64, 96)
        self.context = mlp(96, [64], 64)
        # T3 has four extra DOFs, so this is 502 instead of G1's 442.
        self.query = mlp(HISTORY + self.command_dim + 64, [128, 128], 96, act=nn.ReLU)
        self.body = nn.Embedding(BODY, 96)
        self.film = mlp(96, [64], 192)
        self.attention = nn.MultiheadAttention(96, 32, dropout=0., batch_first=True)
        self.occupancy = mlp(160, [512, 512, 512], 1)

    def forward(self, features):
        proprio, height = features.split((HISTORY + self.command_dim, self.xy.shape[0]), -1)
        xyz = torch.cat((self.xy[None].expand(len(height), -1, -1), height[..., None]), -1)
        spatial = self.conv(height.reshape(len(height), 1, -1, 11)).flatten(2).transpose(1, 2)
        kv = self.project(torch.cat((self.point(xyz), spatial), -1))
        context = self.context(kv).amax(1)
        if self.forward_view:
            # Extra rows inform context and edge convolutions. The action space,
            # label visibility, CE targets and contact affordances stay local.
            xyz, kv = xyz[:, :CELLS], kv[:, :CELLS]
        shared = self.query(torch.cat((proprio, context), -1))
        scale, shift = self.film(self.body.weight).chunk(2, dim=-1)
        q = shared[:, None] * (1 + scale) + shift
        values, attention = self.attention(q, kv, kv, need_weights=True)
        occupancy = self.occupancy(torch.cat((values, context[:, None].expand(-1, BODY, -1)), -1))
        return xyz, attention.float(), occupancy[..., 0].float()

    @staticmethod
    def decode(xyz, weights, logits):
        # Strictly > .5. Top-1 must land exactly on a sensed surface.
        index = weights.argmax(-1)
        points = xyz.gather(1, index[..., None].expand(-1, -1, 3))
        return torch.where(logits[..., None] > 0, points, 0.)

    def plan(self, features):
        return self.decode(*self(features))

    def loss(self, features, target, valid):
        return planner_loss(*self(features), target, valid)


def planner_loss(xyz, attention, logits, target, valid):
    # Eq. 1 and 2. Include the height dimension on risers and edges.
    distance2 = (target[:, :, None] - xyz[:, None]).square().sum(-1)
    soft = (-distance2 / (2 * .1**2)).softmax(-1)
    ce = -(soft * attention.clamp_min(1e-12).log()).sum(-1)
    affordance = (ce * valid).sum() / valid.sum().clamp_min(1)
    occupancy = F.binary_cross_entropy_with_logits(logits, valid.float())
    return affordance, occupancy


class ContactActor(nn.Module):
    """Exact L contact encoder, fixed L normalization and shared decoder. No reference encoder."""
    def __init__(self, command_dim=COMMAND, *, latent_dim=32, forward_view=False):
        super().__init__()
        self.command_dim = command_dim
        self.register_buffer("grid", scan_grid())
        # The tracker grid is also a persistent tensor in Stage 1 checkpoints.
        self.register_buffer("context_grid", scan_grid(True) if forward_view else None, persistent=False)
        self.obs_norm = RunningNorm(87)
        self.contact_encoder = mlp(960 + command_dim, [2048, 1024, 512, 256], latent_dim)
        self.dec = mlp(870 + latent_dim, [2048, 1024, 512, 256], 27)

    def from_stage1(self, ckpt):
        args = ckpt["args"]
        if width(args.get("acp_command", "velocity")) != self.command_dim:
            raise ValueError("Parent ACP command mode mismatch")
        if args.get("acp_latent_dim", 32) != self.contact_encoder[-1].out_features:
            raise ValueError("Parent ACP latent width mismatch")
        if (args["robot"] != "t3_27dof" or not all(args.get(k) for k in
                ("acp", "acp_v5", "acp_dual_encoder", "acp_svm_goal")) or args["hist"] != 10):
            raise ValueError("Expected an L-style T3 Stage 1 checkpoint")
        weights = {k: v for k, v in ckpt["pi"].items()
                   if hasattr(self, "enc") or not k.startswith(("enc.", "goal_norm."))}
        self.load_state_dict(weights, strict=True)
        torch.testing.assert_close(self.grid.cpu(), scan_grid())
        return self

    def sense(self, history, state, boxes, cmd):
        obs = self.obs_norm(history).flatten(1)
        heights = scan(state, boxes, self.grid if self.context_grid is None else self.context_grid)
        inputs = torch.cat((obs[:, -HISTORY:], cmd, heights), -1)
        return obs, heights[:, :CELLS] if self.context_grid is not None else heights, inputs

    @staticmethod
    def pack(obs, heights, plan, cmd):
        crop = heights.reshape(-1, 17, 11)[:, 4:13, 2:9].flatten(1)
        return torch.cat((obs, crop, plan.flatten(1), cmd), -1)

    def forward(self, features):
        z = self.contact_encoder(features).tanh()
        return self.dec(torch.cat((z, features[:, :870]), -1))

    def act(self, planner, history, state, boxes, cmd):
        obs, heights, features = self.sense(history, state, boxes, cmd)
        plan = planner.plan(features)
        return self(self.pack(obs, heights, plan, cmd)), plan
