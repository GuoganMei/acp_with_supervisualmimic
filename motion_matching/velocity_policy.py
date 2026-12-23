"""Run a T3 velocity actor directly against the PartyMimic MuJoCo plant."""

import sys
from collections import deque
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

if __package__:
    from .play_physics import build_model
else:
    from play_physics import build_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from partymimic.env import CONTROL_DT, DECIMATION
from partymimic.robot import get_robot
from partymimic.velocity import VelocityActor


def pad_command(sample):
    """Canonical GLFW pad axes to local forward/left m/s and left-positive yaw rad/s."""
    lx, ly, rx, _, lt = sample[:5]
    fast = np.clip(lt, 0.0, 1.0)
    vx = ly * (0.8 + fast * (1.2 if ly >= 0 else 0.7))
    vy = -lx * (0.55 + fast * 0.45)
    wz = -rx * (0.55 + fast * 0.95) if lx or ly else -rx * 0.55
    return np.array([vx, vy, wz], dtype=np.float32)


def heading(qpos):
    w, x, y, z = qpos[3:7]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class HeadingHold:
    """Optional stick assist. Integrate yaw increments from body gyro and gravity, without absolute heading."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.drift = self.filtered = 0.0

    def correct(self, command, previous_obs):
        if command[2] != 0.0 or max(abs(command[0]), abs(command[1])) <= 0.12:
            self.reset()
            return command
        # ZYX yaw derivative from body angular velocity. Bound the integrator and suppress step oscillation.
        wy, wz = previous_obs[55:57]
        gy, gz = previous_obs[58:60]
        yaw_rate = -(wy * gy + wz * gz) / max(gy * gy + gz * gz, 0.25)
        self.drift = float(np.clip(self.drift + yaw_rate * CONTROL_DT, -0.32, 0.32))
        self.filtered += 0.12 * (self.drift - self.filtered)
        result = command.copy()
        result[2] = np.clip(-self.filtered, -0.25, 0.25)
        return result


class VelocityStep:
    """One control step equals 20 ms. Reset from a neutral pose, with no motion files."""

    actor_type = VelocityActor
    input_label = "Velocity"

    def __init__(self, ckpt, heading_hold=False):
        torch.set_num_threads(1)
        self.actor = self.actor_type.load(ckpt)
        robot = get_robot("t3_27dof")
        self.robot = robot
        self.q0 = np.asarray(robot.default_joint_pos_list())
        self.scale = np.asarray(robot.action_scale_list())
        self.history = np.zeros((self.actor.hist, 87), dtype=np.float32)
        self.action = np.zeros(27, dtype=np.float32)
        self.command = np.zeros(3, dtype=np.float32)
        self.actor_command = np.zeros_like(self.command)
        self.heading_hold = HeadingHold() if heading_hold else None
        self.speeds = deque(maxlen=25)
        self.spawn = (0.0, 0.0, 0.0)
        self._build_plant(())
        self.reset()
        print(
            f"{self.input_label} | {ckpt} | T3 / {self.actor.hist} x 87 proprio + 3 commands | 50 Hz",
            flush=True,
        )

    def _build_plant(self, boxes, *, passive_door=False):
        self.model = build_model(self.robot, boxes, passive_door=passive_door)
        self.data = mj.MjData(self.model)
        self.feet = [
            i
            for i in range(self.model.ngeom)
            if "_foot" in self.model.geom(i).name
            and self.model.geom(i).name.endswith("_collision")
        ]
        if not self.feet or not np.all(
            self.model.geom_type[self.feet] == mj.mjtGeom.mjGEOM_CAPSULE
        ):
            raise ValueError("Expected T3 foot collision capsules")

    def _infer(self, history, command, rotation):
        return self.actor(history, command)

    def set_terrain(self, boxes):
        if boxes:
            raise ValueError("T3 velocity control requires flat ground")

    def toggle_heading_hold(self):
        self.heading_hold = None if self.heading_hold else HeadingHold()

    def reset(self):
        self.fresh, self.stopped = True, False
        self.speeds.clear()
        self.action.fill(0)
        self.history.fill(0)
        self.command.fill(0)
        self.actor_command.fill(0)
        if self.heading_hold:
            self.heading_hold.reset()
        d = self.data
        mj.mj_resetData(self.model, d)
        x, y, yaw = self.spawn
        angle = np.deg2rad(yaw) * 0.5
        d.qpos[:7] = x, y, 0.84, np.cos(angle), 0.0, 0.0, np.sin(angle)
        d.qpos[7:34] = d.ctrl[:] = self.q0
        mj.mj_forward(self.model, d)
        # Seat both feet on the ground using the actual collision capsules.
        feet = self.feet
        radii, half_lengths = self.model.geom_size[feet, :2].T
        bottom = (
            d.geom_xpos[feet, 2] - radii - half_lengths * np.abs(d.geom_xmat[feet, 8])
        )
        d.qpos[2] += 0.001 - bottom.min()
        mj.mj_forward(self.model, d)

    @property
    def measured(self):
        return np.mean(self.speeds, axis=0) if self.speeds else np.zeros(3)

    @property
    def fallen(self):
        d = self.data
        return d.qpos[2] < 0.55 or 1 - 2 * (d.qpos[4:6] @ d.qpos[4:6]) < 0.25

    @torch.inference_mode()
    def advance(self, velocity):
        """Accept SI units directly, including in headless evaluations."""
        velocity = np.asarray(velocity, dtype=np.float32)
        if velocity.shape != (3,) or not np.isfinite(velocity).all():
            raise ValueError("Expected a finite (vx, vy, wz) command")
        self.command[:] = velocity
        self.actor_command[:] = (
            self.heading_hold.correct(velocity, self.history[-1])
            if self.heading_hold
            else velocity
        )
        d = self.data
        rot = np.empty(9)
        mj.mju_quat2Mat(rot, d.qpos[3:7])
        obs = np.concatenate(
            (d.qpos[7:34] - self.q0, d.qvel[6:33], d.qvel[3:6], -rot[6:], self.action)
        )
        if self.fresh:
            self.history[:] = obs
            self.fresh = False
        else:
            self.history[:-1] = self.history[1:]
            self.history[-1] = obs
        actions = self._infer(
            torch.from_numpy(self.history[None]),
            torch.from_numpy(self.actor_command[None]),
            rot.reshape(3, 3),
        )
        action = actions[0].numpy()
        if not np.isfinite(action).all():
            raise RuntimeError("Non-finite velocity action")
        np.clip(action, -20.0, 20.0, out=self.action)
        d.ctrl[:] = self.q0 + self.scale * self.action
        yaw = heading(d.qpos)
        xy = d.qpos[:2].copy()
        mj.mj_step(self.model, d, nstep=DECIMATION)
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise RuntimeError("Non-finite MuJoCo state")
        dx, dy = d.qpos[:2] - xy
        c, s = np.cos(yaw), np.sin(yaw)
        turn = (heading(d.qpos) - yaw + np.pi) % (2 * np.pi) - np.pi
        self.speeds.append(
            np.array([c * dx + s * dy, c * dy - s * dx, turn]) / CONTROL_DT
        )
        return d.qpos[:34].copy()

    def __call__(self, pad, reset=False):
        if reset:
            self.reset()
        target = pad_command(pad)
        buttons = int(pad[6])
        if buttons & 1:  # A / Space
            self.stopped = True
        elif buttons & 128 and not target.any():  # Start / Enter only at neutral
            self.stopped = False
        if self.stopped:
            target.fill(0)
        # Short, bounded ramps for keyboard steps and full-stick reversals.
        delta = np.clip(
            target - self.command, [-0.08, -0.05, -0.09], [0.08, 0.05, 0.09]
        )
        pose = self.advance(self.command + delta)
        return pose, (*self.command, 0, 0, 0, 0, self.stopped)
