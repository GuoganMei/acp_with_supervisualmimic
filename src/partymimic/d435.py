"""T3 Hip50 pinhole depth sensor. Distances are optical Z in metres, not ray length.

The X axis of d435_hip_gym_link is the forward optical axis. Image columns
grow to the right (-Y), rows down (-Z). Only the floor and OBBs are rendered.
"""

import math

import torch

from .terrain import BOX, BOXES

OFFSET = (0.105300292, 0.0175, 0.06121739)
PITCH = 0.872664626
WIDTH, HEIGHT = 32, 18
# CLI names are width x height. Tensor and image shapes are (height, width).
DEFAULT_RESOLUTION = "32x18"
RESOLUTIONS = {DEFAULT_RESOLUTION: (HEIGHT, WIDTH), "87x58": (58, 87), "48x32": (32, 48)}
HFOV, VFOV = 87.0, 58.0
NEAR, FAR = 0.25, 4.0


def pixel_rays(resolution=DEFAULT_RESOLUTION):
    """Each unnormalised ray has unit projection onto the optical axis."""
    h, w = RESOLUTIONS[resolution]
    u = (1 - (2 * torch.arange(w) + 1) / w) * math.tan(math.radians(HFOV / 2))
    v = (1 - (2 * torch.arange(h) + 1) / h) * math.tan(math.radians(VFOV / 2))
    z, y = torch.meshgrid(v, u, indexing="ij")
    c, s = math.cos(PITCH), math.sin(PITCH)
    return torch.stack((c + s * z, y, c * z - s), -1).reshape(-1, 3)


def intersect(origin, rays, boxes):
    """Torch reference for batched closest hits. Supports arbitrary upright, yawed boxes."""
    z = rays[..., 2]
    floor = torch.where(z < -1e-7, -origin[:, 2:3] / z.clamp(max=-1e-7), FAR)
    b = boxes[:, None]
    c, s = b[..., 6].cos(), b[..., 6].sin()

    def rotate(vec):
        x, y, z = vec.unbind(-1)
        return torch.stack(torch.broadcast_tensors(x * c + y * s, y * c - x * s, z), -1)

    o = rotate(origin[:, None, None] - b[..., :3])
    d = rotate(rays[:, :, None, :])
    inv = 1.0 / torch.where(d.abs() < 1e-8, 1e-8, d)
    a, h = -o * inv, b[..., 3:6] * inv.abs()
    entry, exit = (a - h).amax(-1), (a + h).amin(-1)
    hit = torch.where((exit >= entry) & (entry > 0), entry, FAR)
    return torch.minimum(floor, hit.amin(-1)).clamp(NEAR, FAR)


class D435:
    def __init__(self, device="cpu", resolution=DEFAULT_RESOLUTION):
        self.rays = pixel_rays(resolution).to(device)
        self.offset = torch.tensor(OFFSET, device=device)
        self.shape = RESOLUTIONS[resolution]

    @torch.no_grad()
    def render(self, p, rotation, boxes, noise=False):
        """Stop gradients at the rendered image, including on imagined states."""
        origin = p + (rotation @ self.offset)
        boxes = boxes.reshape(len(p), -1, BOX)
        if p.is_cuda:
            from .d435_cuda import raycast

            depth = raycast(origin, rotation, self.rays, boxes)
        else:
            depth = intersect(origin, self.rays @ rotation.transpose(1, 2), boxes)
        if noise:
            depth = (depth + torch.randn_like(depth) * 0.004).clamp(NEAR, FAR)
        return depth.view(-1, *self.shape)

    def observe(self, state, xi):
        return self.render(state[0], state[1], xi[:, -BOXES * BOX :], noise=True)
