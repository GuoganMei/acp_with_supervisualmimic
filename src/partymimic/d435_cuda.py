"""Fused, graph-capturable first-hit depth rendering. One program per image tile."""

import torch
import triton
import triton.language as tl

from .d435 import FAR, NEAR


@triton.jit
def _inverse(x):
    return 1.0 / tl.where(tl.abs(x) < 1.0e-8, 1.0e-8, x)


@triton.jit
def _cast(
    O,
    R,
    D,
    B,
    OUT,
    M: tl.constexpr,
    N: tl.constexpr,
    TILE: tl.constexpr,
    MIN_D: tl.constexpr,
    MAX_D: tl.constexpr,
    BATCHED: tl.constexpr,
):
    i = tl.program_id(0)
    j = tl.program_id(1) * TILE + tl.arange(0, TILE)
    r = R + i * 9
    if BATCHED:
        D = D + i * N * 3
    x = tl.load(D + j * 3, j < N, 0.0)
    y = tl.load(D + j * 3 + 1, j < N, 0.0)
    z = tl.load(D + j * 3 + 2, j < N, 0.0)
    dx = x * tl.load(r) + y * tl.load(r + 1) + z * tl.load(r + 2)
    dy = x * tl.load(r + 3) + y * tl.load(r + 4) + z * tl.load(r + 5)
    dz = x * tl.load(r + 6) + y * tl.load(r + 7) + z * tl.load(r + 8)
    ox, oy, oz = tl.load(O + i * 3), tl.load(O + i * 3 + 1), tl.load(O + i * 3 + 2)
    iz = _inverse(dz)
    dist = tl.where(dz < -1.0e-7, -oz * iz, MAX_D)
    for k in range(M):
        b = B + (i * M + k) * 7
        cz = tl.load(b + 2)
        if cz > -9.0:
            cx, cy = tl.load(b) - ox, tl.load(b + 1) - oy
            yaw = tl.load(b + 6)
            c, s = tl.cos(yaw), tl.sin(yaw)
            ix, iy = _inverse(c * dx + s * dy), _inverse(c * dy - s * dx)
            a, q, t = (c * cx + s * cy) * ix, (c * cy - s * cx) * iy, (cz - oz) * iz
            h, u, v = (
                tl.load(b + 3) * tl.abs(ix),
                tl.load(b + 4) * tl.abs(iy),
                tl.load(b + 5) * tl.abs(iz),
            )
            entry = tl.maximum(tl.maximum(a - h, q - u), t - v)
            leave = tl.minimum(tl.minimum(a + h, q + u), t + v)
            dist = tl.where(
                (entry > 0) & (entry <= leave), tl.minimum(dist, entry), dist
            )
    tl.store(OUT + i * N + j, tl.minimum(tl.maximum(dist, MIN_D), MAX_D), j < N)


def raycast(origin, rotation, rays, boxes, batched=None):
    n = len(rays)
    out = origin.new_empty(len(origin), n)
    _cast[(len(origin), triton.cdiv(n, 256))](
        origin.contiguous(),
        rotation.contiguous(),
        (rays if batched is None else batched).contiguous(),
        boxes.contiguous(),
        out,
        boxes.shape[1],
        n,
        256,
        NEAR,
        FAR,
        batched is not None,
        num_warps=4,
    )
    return out


@triton.jit
def _occlude(O, D, C, R, DEPTH, N: tl.constexpr, K: tl.constexpr, T: tl.constexpr):
    i = tl.program_id(0)
    j = tl.program_id(1) * T + tl.arange(0, T)
    x = tl.load(D + (i * N + j) * 3, j < N, 0.0)
    y = tl.load(D + (i * N + j) * 3 + 1, j < N, 0.0)
    z = tl.load(D + (i * N + j) * 3 + 2, j < N, 0.0)
    a = x * x + y * y + z * z
    best = tl.load(DEPTH + i * N + j, j < N, 3.0)
    for k in range(K):
        base = C + (i * K + k) * 6
        ax = tl.load(base) - tl.load(O + 3 * i)
        ay = tl.load(base + 1) - tl.load(O + 3 * i + 1)
        az = tl.load(base + 2) - tl.load(O + 3 * i + 2)
        bx = tl.load(base + 3) - tl.load(O + 3 * i)
        by = tl.load(base + 4) - tl.load(O + 3 * i + 1)
        bz = tl.load(base + 5) - tl.load(O + 3 * i + 2)
        ux, uy, uz = bx - ax, by - ay, bz - az
        inv = 1.0 / tl.maximum(1e-12, ux * ux + uy * uy + uz * uz)
        rr = tl.load(R + k) * tl.load(R + k)
        pa, pb = x * ax + y * ay + z * az, x * bx + y * by + z * bz
        ca, cb = ax * ax + ay * ay + az * az - rr, bx * bx + by * by + bz * bz - rr
        ha, hb = pa * pa - a * ca, pb * pb - a * cb
        ta, tb = (
            (pa - tl.sqrt(tl.maximum(ha, 0.0))) / a,
            (pb - tl.sqrt(tl.maximum(hb, 0.0))) / a,
        )
        best = tl.where((ha >= 0) & (ta > 0), tl.minimum(ta, best), best)
        best = tl.where((hb >= 0) & (tb > 0), tl.minimum(tb, best), best)
        du, au = pb - pa, ax * ux + ay * uy + az * uz
        qa = tl.maximum(a - du * du * inv, 1e-9)
        qb = pa - du * au * inv
        disc = qb * qb - qa * (ca - au * au * inv)
        t = (qb - tl.sqrt(tl.maximum(0.0, disc))) / qa
        h = (du * t - au) * inv
        best = tl.where(
            (disc >= 0) & (t > 0) & (h >= 0) & (h <= 1), tl.minimum(t, best), best
        )
    tl.store(DEPTH + i * N + j, best, j < N)


def occlude(origin, directions, ends, radius, depth):
    n = directions.shape[1]
    _occlude[(len(origin), triton.cdiv(n, 256))](
        origin.contiguous(),
        directions.contiguous(),
        ends.contiguous(),
        radius,
        depth,
        n,
        len(radius),
        256,
    )
    return depth


@triton.jit
def _depth_artifacts(
    IMAGE,
    GRAD,
    CHANCE,
    DELTA,
    BLOBS,
    OUT,
    FAR_Z: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    T: tl.constexpr,
):
    # One tile per image row. The two 3x3 maxima are boolean ORs. The
    # background test uses the jittered image, so compute it in a second pass.
    row = tl.program_id(0)
    x = tl.arange(0, T)
    y = row % H
    i = row * W + x
    valid = x < W
    if BLOBS is None:
        spread = tl.full((T,), False, tl.int1)
        for dy in tl.static_range(-1, 2):
            for dx in tl.static_range(-1, 2):
                inside = (
                    (x + dx >= 3) & (x + dx < W - 3) & (y + dy >= 3) & (y + dy < H - 3)
                )
                k = i + dy * W + dx
                grad = tl.load(GRAD + k, inside, 0.0)
                chance = tl.load(CHANCE + k, inside, 1.0)
                spread = spread | ((grad > 1.0) & (chance < 0.9))
        dy0 = tl.load(DELTA + i, valid, 0)
        dx0 = tl.load(DELTA + i + tl.num_programs(0) * W, valid, 0)
        src = tl.where(spread, i + dy0 * W + dx0, i)
        val = tl.load(IMAGE + src, valid, 0.0)
    else:
        bg = tl.full((T,), False, tl.int1)
        inside = (x >= 3) & (x < W - 3) & (y >= 3) & (y < H - 3)
        for dy in tl.static_range(-1, 2):
            for dx in tl.static_range(-1, 2):
                bg = bg | (tl.load(IMAGE + i + dy * W + dx, inside, 0.0) > 2.5)
        grad = tl.load(GRAD + i, valid, 0.0)
        chance = tl.load(CHANCE + i, valid, 1.0)
        blob = tl.load(BLOBS + i, valid, 0.0)
        val = tl.load(IMAGE + i, valid, 0.0)
        drop = (bg & (grad > 0.6) & (chance < 0.7)) | (
            (blob < -1.8273432) & (val < 2.0) & (val > 0.2)
        )
        val = tl.where(drop, FAR_Z, val)
    tl.store(OUT + i, val, valid)


def depth_artifacts(image, gradient, chance, delta, blobs, far):
    b, h, w = image.shape
    image = image.contiguous()
    shifted, out = torch.empty_like(image), torch.empty_like(image)
    kernel = _depth_artifacts[(b * h,)]
    kernel(
        image,
        gradient,
        chance,
        delta,
        None,
        shifted,
        far,
        h,
        w,
        triton.next_power_of_2(w),
    )
    kernel(
        shifted,
        gradient,
        chance,
        None,
        blobs,
        out,
        far,
        h,
        w,
        triton.next_power_of_2(w),
    )
    return out
