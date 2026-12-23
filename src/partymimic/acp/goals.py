"""Reference-free Stage 3 worlds. The terrain type is used only by reset, rewards and replay."""
import torch

from ..rotations import yaw_mat
from ..terrain import BOXES, PARK, top
from .hindsight import qualify_goal

TIMEOUT = 750
MAX_STAIRS = 7
ROUTE_DIM = 7  # goal xyz, heading, cruise speed, terrain type, elapsed ticks
STAND = .836  # sole is at -0.83519 m in the T3_27 default pose
TYPES = ("flat", "box", "stairs")


def heading_error(rot, route):
    heading = torch.atan2(rot[:, 1, 0], rot[:, 0, 0])
    delta = route[:, 3] - heading
    return torch.atan2(delta.sin(), delta.cos())


def goal_command(state, route):
    """Bounded goal direction, decelerating within .5 m, expressed in joystick units."""
    p, rot = state[:2]
    delta = route[:, :2] - p[:, :2]
    local = (delta[:, None] @ yaw_mat(rot)[:, :2, :2]).squeeze(1)
    speed = route[:, 4:5] / delta.norm(dim=-1, keepdim=True).clamp_min(.5)
    turn = (1.5 * heading_error(rot, route)).clamp(-1.5, 1.5)
    return torch.cat((local * speed, turn[:, None]), -1)


def difficulty(level, ema, best, early):
    success = (best < .5) & ~early
    updated = torch.lerp(ema, success.float(), .2)
    promotion = success & (updated > .5)
    return (level + promotion.long() - (best > 1.).long()).clamp(0, 9), updated


def goal_failure(state, boxes, soft):
    p, rot = state[:2]
    heading = yaw_mat(rot)[:, :2, 0] * .30
    points = torch.stack((p[:, :2], p[:, :2] - heading, p[:, :2] + heading), 1)
    floor = top(boxes, points[..., 0], points[..., 1]).amin(-1)
    # A vaulted box requires near-horizontal pelvis pitch. Do not penalize
    # legitimate hand support like a fall on the flat.
    dz = p[:, 2] - floor
    tilt = rot[:, 2, 2]
    if soft:
        return torch.sigmoid(torch.maximum((.28 - dz) / .025, (-.42 - tilt) / .045))
    return (dz < .28) | (tilt < -.42)


class Goals:
    def __init__(self, n, device, *, xy_goal=False, kinds=3):
        self.xy_goal = xy_goal
        self.kinds = kinds
        ids = torch.arange(n, device=device)
        self.is_goal = (ids % 2 == 1)
        self.kind = (ids // 2) % 3
        self.level = torch.zeros_like(ids)
        self.ema = torch.zeros(n, device=device)
        self.best = torch.full_like(self.ema, 1e3)
        self.work = torch.zeros_like(self.ema)
        self.cutoff = torch.full_like(ids, TIMEOUT)
        self.route = torch.zeros(n, ROUTE_DIM, device=device)
        self.park = self.route.new_tensor(PARK).expand(n, BOXES, 7)
        self.i = torch.arange(BOXES, device=device)[None]
        self.stats = self.ema.new_zeros(3, 5)
        self.settled = torch.zeros_like(ids)
        self.over_box = torch.zeros_like(self.is_goal)
        self.outcomes = self.ema.new_zeros(30, 3)

    def draw(self):
        """All goal sites are reachable patches on the ground or on a large final tread."""
        u = torch.rand(len(self.kind), 12, device=self.kind.device) * 2 - 1
        a = self.level.float() / 9
        flat, stairs = self.kind == 0, self.kind == 2
        begin = 1.90 + u[:, 0] * (.16 + .45 * a)
        lateral = u[:, 1] * (.015 + .09 * a)
        yaw = u[:, 2] * (.025 + .17 * a)
        count = torch.where(stairs, MAX_STAIRS - 2 + (self.level >= 3).long() + (self.level >= 7).long(), 1)
        rise = torch.where(stairs, .105 + .085*a + .008*u[:, 3], .58 + .035*a*u[:, 3])
        depth = torch.where(stairs, .32 - .06*a + .03*u[:, 4], .915 + .11*a*u[:, 4])
        width = torch.where(stairs, .65 + .12*u[:, 5], .8 + .08*a*u[:, 5])
        i = self.i
        final = stairs[:, None] & (i == count[:, None] - 1)
        half = torch.where(final, 1.65, .5 * depth[:, None])
        along = i * depth[:, None] + half
        x = begin[:, None] + along * yaw.cos()[:, None]
        y = lateral[:, None] + along * yaw.sin()[:, None]
        z = .5 * rise[:, None] * (i + 1)
        boxes = torch.stack((x, y, z, half, width[:, None].expand_as(x), z,
                             yaw[:, None].expand_as(x)), -1)
        boxes = torch.where((~flat[:, None] & (i < count[:, None]))[..., None], boxes, self.park)
        travel = depth * torch.where(stairs, count - 1, count) + 1.35 + u[:, 6] * .25
        gx = torch.where(flat, 3.5 + 1.2*u[:, 7], begin + travel * yaw.cos())
        gy = torch.where(flat, (1.4*a + .2)*u[:, 8], lateral + travel * yaw.sin())
        gz = torch.where(stairs, count * rise, 0.) + STAND
        if self.xy_goal:
            # Preserve route buffer layout. Neither reserved slot reaches the policy.
            heading = speed = torch.zeros_like(gx)
        else:
            heading = torch.where(flat, torch.atan2(gy, gx), yaw)
            speed = torch.where(flat, .95 + .55*u[:, 9],
                                torch.where(stairs, .62 + .12*u[:, 9], .7 + .23*u[:, 9]))
        route = torch.stack((gx, gy, gz, heading, speed, self.kind, self.work * 0), -1)
        return boxes, route, (.08 + .32*a) * u[:, 10]

    def reset(self, env, done):
        boxes, route, yaw = self.draw()
        mask = done & self.is_goal
        self.route.copy_(torch.where(mask[:, None], route, self.route))
        self.best.masked_fill_(mask, 1e3)
        self.work.masked_fill_(mask, 0.)
        self.cutoff.masked_fill_(mask, TIMEOUT)
        self.settled.masked_fill_(mask, 0)
        self.over_box.masked_fill_(mask, False)
        idx, sim = env.robot.indexing, env.sim.data
        qpos, qvel = sim.qpos, sim.qvel
        zero = torch.zeros_like(yaw)
        z = STAND + .025 * torch.rand_like(yaw)
        pose = torch.stack((zero, zero, z, (yaw/2).cos(), zero, zero, (yaw/2).sin()), -1)
        pose[:, :3] += env.scene.env_origins
        q = env.default_q + .04 * (torch.rand_like(env.a_prev) * 2 - 1)
        for address, value in ((idx.free_joint_q_adr, pose), (idx.joint_q_adr, q)):
            qpos[:, address] = torch.where(mask[:, None], value, qpos[:, address])
        for address in (idx.free_joint_v_adr, idx.joint_v_adr):
            qvel[:, address] = torch.where(mask[:, None], 0., qvel[:, address])
        target = env.robot.data.joint_pos_target
        target.copy_(torch.where(mask[:, None], q, target))
        sl = env.layout.slices["terrain"]
        env.xi[:, sl] = torch.where(mask[:, None], boxes.flatten(1), env.xi[:, sl])
        env._place_terrain(env.xi[:, sl].unflatten(-1, (BOXES, 7)))

    def measure_outcome(self, state, first, done, term):
        """Diagnostics only. Keep replay admission and curriculum on the paper's criteria."""
        p, rot = state[:2]
        delta = self.route[:, :3] - p
        inside = qualify_goal(delta[:, :2].norm(dim=-1), delta[:, 2])
        self.settled.copy_(torch.where(inside & (rot[:, 2, 2] > .75), self.settled + 1, 0))
        dx, dy = (p[:, :2] - first[:, :2]).unbind(-1)
        c, s = first[:, 6].cos(), first[:, 6].sin()
        above = ((dx*c + dy*s).abs() < first[:, 3]) & ((dy*c - dx*s).abs() < first[:, 4])
        self.over_box.logical_or_(above & (p[:, 2] > first[:, 2] + first[:, 5] + .57))
        ended = done & self.is_goal
        settled = ended & ~term & (self.settled >= 20)
        passed = settled & ((self.kind != 1) | self.over_box)
        self.outcomes.index_add_(0, self.kind * 10 + self.level,
                                 torch.stack((ended, settled, passed), -1).float())

    def advance(self, position, power, step, done, term):
        delta = self.route[:, :3] - position
        distance = delta[:, :2].norm(dim=-1)
        self.best.copy_(torch.minimum(self.best, torch.where(delta[:, 2].abs() < .1, distance, 1e3)))
        self.work.add_(power * .02)
        self.cutoff.copy_(torch.where((distance < .2) & (step < self.cutoff), step, self.cutoff))
        ended = done & self.is_goal
        success = self.best < .5
        tile = self.kinds + self.kind * 10 + self.level
        quality = self.work / self.route[:, :2].norm(dim=-1).clamp_min(.5)
        level, rate = difficulty(self.level, self.ema, self.best, term)
        indicators = torch.stack((ended, ended & success, ended & success & ~term, ended & term,
                                   ended * self.level), -1).float()
        self.stats.index_add_(0, self.kind, indicators)
        self.level.copy_(torch.where(ended, level, self.level))
        self.ema.copy_(torch.where(ended, rate, self.ema))
        self.route[:, 6].copy_(step)
        return tile, quality, success
