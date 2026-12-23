"""One geometry for rendering, MuJoCo contacts and mm_core's terrain frame."""
import math
import struct

import mujoco as mj
import numpy as np

PRESETS = {
    "flat": (0, 0, 0),
    "door": (0, 0, 0),
    "box58": (1, .58, .915),
    "up10": (6, .10, .40),
    "up15": (6, .15, .32),
    "up18": (6, .18, .30),
    "down15": (-6, .15, .32),
    "bridge": (4, .12, .36),
}


def stairs(name):
    count, rise, run = PRESETS[name]
    if name == "box58":
        # Rotate V4's ±Y approach to +X. MuJoCo sizes are half extents.
        width = 1.6  # Match the training box.
        return (((1.6 + run/2, 0., rise/2), (run/2, width/2, rise/2)),)
    boxes = []

    def add(a, b, level):
        h = level * rise / 2
        boxes.append((((a+b)/2, 0., h), ((b-a)/2, 1.6, h)))

    start = 1.6
    if count < 0:
        add(-8, start, -count)
        for i in range(-count-1):
            add(start+i*run, start+(i+1)*run, -count-i-1)
    elif count:
        for i in range(count-1):
            add(start+i*run, start+(i+1)*run, i+1)
        top = start+(count-1)*run
        end = top+1.8 if name == "bridge" else 14.
        add(top, end, count)
        if name == "bridge":
            for i in range(count-1):
                add(end+i*run, end+(i+1)*run, count-i-1)
    return tuple(boxes)


class World:
    def __init__(self, policy=None):
        self.policy = policy
        self.closed_loop = True
        self.configure("flat", (0, 0, 0))

    def configure(self, terrain, spawn):
        self.boxes = stairs(terrain)
        self.anchor_at(spawn)
        if self.policy:
            if terrain == "door":
                self.policy.set_terrain((), passive_door=True)
            else:
                self.policy.set_terrain(self.boxes)

    def anchor_at(self, spawn):
        """Move only the MM coordinate origin, leaving physics and terrain intact."""
        self.xy = np.array(spawn[:2], dtype=float)
        self.z = float(self.height(*self.xy))
        self.angle = math.radians(spawn[2])
        c, s = math.cos(self.angle), math.sin(self.angle)
        self.rotation = np.array([[c, -s], [s, c]])
        self.quat = np.array([math.cos(self.angle/2), 0., 0., math.sin(self.angle/2)])

    def height(self, x, y):
        z = np.zeros(np.broadcast(x, y).shape)
        for (cx, cy, _), (dx, dy, dz) in self.boxes:
            mask = (x >= cx-dx) & (x < cx+dx) & (np.abs(y-cy) <= dy)
            z[mask] = 2*dz
        return z

    def observe(self, trace):
        self.root = trace[:2]
        self.center = trace[2:] if np.isfinite(trace[2:]).all() else self.root

    def feedback(self, reset):
        # Match RobotSample in play_feedback.hpp. The IMU yaw is removed in leg FK.
        if reset or not self.policy or not self.closed_loop:
            return bytes(33*8)
        data = self.policy.data
        q = data.qpos
        xy = (q[:2]-self.xy) @ self.rotation
        a, b, c, d = q[3:7]
        yaw = np.arctan2(2*(a*d+b*c), 1-2*(b*b+c*c)) - self.angle
        if abs(yaw) > math.pi:
            yaw = math.remainder(yaw, math.tau)
        return struct.pack("=33d", 1., *xy, q[2]-self.z, yaw, *q[7:19],
                           *data.qvel[6:18], a, b, c, d)

    def frame(self, reset):
        # Align to the smoothed MM anchor before sampling the 4 cm grid.
        res = .04
        shift = np.zeros(2)
        if reset or not hasattr(self, "anchor"):
            self.center = np.zeros(2)
        elif self.policy:
            robot = (self.policy.data.qpos[:2]-self.xy) @ self.rotation
            shift = (self.center-robot)/res
        if not reset and hasattr(self, "anchor") and np.array_equal(shift, self.shift):
            if np.linalg.norm(self.center-self.anchor) < .5:
                return b""
        self.anchor, self.shift = self.center.copy(), shift
        origin = np.floor(self.center/res+.5)*res - 100*res
        axis = (np.arange(200)+.5)*res
        x, y = origin-shift*res
        u, v = axis+x, axis[:, None]+y
        c, s = self.rotation[:, 0]
        wx, wy = self.xy[0]+c*u-s*v, self.xy[1]+s*u+c*v
        grid = (self.height(wx, wy)-self.z).astype("=f4")
        # Keep exactly the cell centers and float32 samples sent to the runtime.
        self.samples = (wx, wy, grid)
        self.cloud = None
        return b"-2\n"+struct.pack("=5d", *self.center, *origin, res)+grid.tobytes()

    def step(self, pad, reset=False):
        poses, ctl = self.native(pad, reset)
        poses = np.ascontiguousarray(poses)
        rows = poses.reshape(-1, 34)
        rows[:, :2] = rows[:, :2] @ self.rotation.T + self.xy
        rows[:, 2] += self.z
        if self.angle:
            for row in rows:
                mj.mju_mulQuat(row[3:7], self.quat, row[3:7].copy())
        return poses, ctl

    def draw(self, scene):
        if getattr(self.policy, "passive_door", False):
            # The display model contains only the robot. Draw the actual free hinge pose.
            model, data = self.policy.model, self.policy.data
            mj.mj_fwdPosition(model, data)
            for name in ("door_panel", "door_bar"):
                i = model.geom(name).id
                mj.mjv_initGeom(scene.geoms[scene.ngeom], model.geom_type[i], model.geom_size[i],
                                data.geom_xpos[i], data.geom_xmat[i], model.geom_rgba[i])
                scene.ngeom += 1
        for i, (pos, size) in enumerate(self.boxes):
            color = [.36,.49,.61,1] if i%2 else [.47,.60,.72,1]
            mj.mjv_initGeom(scene.geoms[scene.ngeom], mj.mjtGeom.mjGEOM_BOX,
                            size, pos, np.eye(3).ravel(), color)
            scene.ngeom += 1

    def draw_elevation(self):
        # Draw immediately after mjr_render, using its camera and depth buffer.
        from OpenGL import GL

        if self.cloud is None:
            x, y, grid = self.samples
            points = np.empty((*grid.shape, 6), dtype=np.float32)
            points[..., 3], points[..., 4] = x, y
            z = grid+self.z
            points[..., 5] = z+.005  # lift markers off the surface to avoid z-fighting
            t = np.clip(z/1.08, 0, 1)
            points[..., 0] = .10+.90*t
            points[..., 1] = .92
            points[..., 2] = 1.-.84*t
            self.cloud = points.reshape(-1, 6)
        GL.glPushAttrib(GL.GL_ALL_ATTRIB_BITS)
        GL.glPushClientAttrib(GL.GL_CLIENT_VERTEX_ARRAY_BIT)
        try:
            GL.glDisable(GL.GL_LIGHTING)
            GL.glDisable(GL.GL_TEXTURE_2D)
            GL.glDisable(GL.GL_FOG)
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glPointSize(2.5)
            GL.glInterleavedArrays(GL.GL_C3F_V3F, 0, self.cloud)
            GL.glDrawArrays(GL.GL_POINTS, 0, len(self.cloud))
        finally:
            GL.glPopClientAttrib()
            GL.glPopAttrib()
