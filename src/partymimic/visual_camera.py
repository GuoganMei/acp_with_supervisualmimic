"""Hip50 D435 for the CNN branch. Inputs and outputs remain in metres."""

import math

import torch
import torch.nn.functional as F

from .d435 import D435, intersect
from .rotations import rpy_to_mat
from .terrain import XI_DIM


def occlude_cpu(origin, directions, ends, radius, depth):
    # Intersect both spherical caps and the bounded cylinder. Rays have optical Z = 1.
    d = directions
    a = d.square().sum(-1)
    best = depth
    for i in range(len(radius)):
        x, y = (ends[:, i] - origin[:, None]).unbind(1)
        u = y - x
        inv = u.square().sum(-1, keepdim=True).clamp_min(1e-12).reciprocal()
        for v in (y, x):
            proj = (d * v[:, None]).sum(-1)
            c = v.square().sum(-1, keepdim=True) - radius[i] ** 2
            disc = proj.square() - a * c
            t = (proj - disc.relu().sqrt()) / a
            best = torch.where((disc >= 0) & (t > 0), torch.minimum(best, t), best)
        du = (d * u[:, None]).sum(-1)
        xu = (x * u).sum(-1, keepdim=True)
        qa = (a - du.square() * inv).clamp_min(1e-9)
        qb = proj - du * xu * inv
        disc = qb.square() - qa * (c - xu.square() * inv)
        t = (qb - disc.relu().sqrt()) / qa
        h = (du * t - xu) * inv
        best = torch.where(
            (disc >= 0) & (t > 0) & (h >= 0) & (h <= 1), torch.minimum(best, t), best
        )
    return best


def delayed(history, lag):
    """Five states ordered oldest first. Select the 3- or 4-tick-old exposure per row."""
    return torch.where((lag == 4)[:, None], history[:, 0], history[:, 1])


def camera_state(p, r, q):
    return torch.cat((p, r.flatten(-2), q), -1).detach()


class VisualCamera(D435):
    def __init__(self, probe, device="cpu", resolution="87x58"):
        super().__init__(device, resolution)
        height, width = self.shape
        self.probe = probe
        self.near, self.far = 0.3, 3.0
        y, x = torch.meshgrid(
            torch.arange(height, device=device),
            torch.arange(width, device=device),
            indexing="ij",
        )
        self.y, self.x = y, x
        self.inner = (x >= 3) & (x < width - 3) & (y >= 3) & (y < height - 3)
        k = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=device
        )
        self.edge = torch.stack([k, k.T])[:, None]
        self.angles = torch.tensor([2.5, 3.0, 2.5], device=device) * (math.pi / 180)

    def corrupt(self, image, bias):
        gradient = F.conv2d(image[:, None], self.edge, padding=1).norm(dim=1)
        chance = torch.rand_like(image)
        delta = torch.randint(
            -1, 2, (2, *image.shape), device=image.device, dtype=torch.int32
        )
        blobs = F.interpolate(
            torch.randn(len(image), 1, 4, 5, device=image.device),
            self.shape,
            mode="bicubic",
            align_corners=True,
        )[:, 0]
        # 1.3rd percentile of 4096 bicubic 4x5 fields at 58x87 (CPU generator seed 0).
        if image.is_cuda:
            from .d435_cuda import depth_artifacts

            image = depth_artifacts(image, gradient, chance, delta, blobs, self.far)
        else:
            swap = self.inner & (gradient > 1) & (chance < 0.9)
            spread = F.max_pool2d(swap[:, None].float(), 3, 1, 1)[:, 0] > 0
            height, width = self.shape
            idx = (self.y + delta[0]).remainder(height) * width + (
                self.x + delta[1]
            ).remainder(width)
            image = torch.where(
                spread, image.flatten(1).gather(1, idx.flatten(1)).view_as(image), image
            )
            background = F.max_pool2d(image[:, None], 3, 1, 1)[:, 0] > 2.5
            drop = self.inner & (gradient > 0.6) & background & (chance < 0.7)
            drop = drop | ((blobs < -1.8273432) & (image < 2.0) & (image > 0.2))
            image = torch.where(drop, self.far, image)
        return image + 0.03 * (torch.randn_like(image) + bias[:, None, None])

    @torch.no_grad()
    def calibration(self, noise):
        """Fixed within one imagined trajectory, in the pelvis frame."""
        offset = self.offset + 0.025 * noise[:, :3]
        rays = self.rays.expand(len(noise), -1, 3)
        rays = rays @ rpy_to_mat(noise[:, 3:6] * self.angles).transpose(1, 2)
        bias = math.sqrt(2) * torch.erfinv(noise[:, 6].clamp(-0.999999, 0.999999))
        return offset, rays, bias

    def exposure(self, p, r, q, boxes, noise=None):
        return self._render(
            p, r, q, boxes, None if noise is None else self.calibration(noise)
        )

    @torch.no_grad()
    def _render(self, p, r, q, boxes, calibration):
        if calibration is None:
            offset = self.offset.expand(len(p), 3)
            rays = self.rays.expand(len(p), -1, 3)
        else:
            offset, rays, bias = calibration
        origin = p + (r @ offset.unsqueeze(-1)).squeeze(-1)
        ends = self.probe.capsules(q)
        if p.is_cuda:
            from .d435_cuda import occlude, raycast

            # Rays already include mount jitter, so cast the transformed directions.
            depth = raycast(origin, r, self.rays, boxes, rays)
            depth = occlude(offset, rays, ends, self.probe.rad, depth)
        else:
            depth = intersect(origin, rays @ r.transpose(1, 2), boxes)
            depth = occlude_cpu(offset, rays, ends, self.probe.rad, depth)
        image = depth.clamp(self.near, self.far).reshape(-1, *self.shape)
        if calibration is None:
            return image
        return self.corrupt(image, bias)

    def read(self, history, xi, noise):
        return self.read_calibrated(history, xi, self.calibration(noise))

    def read_calibrated(self, history, xi, calibration):
        lag = torch.randint(3, 5, (len(history),), device=history.device)
        row = delayed(history, lag)
        if row.shape[-1] == 12 + 27 + 14:
            # Door geometry must be sampled at the same instant as the body pose.
            scene = row[:, -14:].reshape(-1, 2, 7)
            row = row[:, :-14]
        else:
            scene = xi[:, -XI_DIM:].reshape(len(xi), -1, 7)[:, :self.probe.box_count]
        return self._render(
            row[:, :3],
            row[:, 3:12].reshape(-1, 3, 3),
            row[:, 12:],
            scene,
            calibration,
        )
