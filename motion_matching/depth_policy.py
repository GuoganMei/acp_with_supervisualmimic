"""Direct D435 control with optional perceptive MM reference comparison."""

from pathlib import Path

import mujoco as mj
import numpy as np
import torch

if __package__:
    from .play_world import stairs
    from .velocity_policy import VelocityStep, heading
else:
    from play_world import stairs
    from velocity_policy import VelocityStep, heading

from partymimic.d435 import D435, FAR, NEAR
from partymimic.acp.commands import encode_xy
from partymimic.depth import DepthActor
from partymimic.env import CONTROL_DT
from partymimic.terrain import PARK


class DepthStep(VelocityStep):
    """Run the same joint controller as flat play with checkpoint-specific D435 latency."""

    actor_type = DepthActor

    @property
    def input_label(self):
        if self.actor.depth_goal_xy:
            return "Goal XY | zero terrain"
        if self.actor.depth_zero_terrain:
            return f"Flat | zero depth {self.actor.vision.resolution}"
        return f"D435 {self.actor.vision.resolution}" + (
            " + task mode" if self.actor.depth_terrain_cmd else ""
        )

    def __init__(self, ckpt, heading_hold=False):
        self.checkpoint = Path(ckpt)
        self.reference = None
        self.reference_active = False
        self.reference_error = ""
        self.passive_door = False
        self.boxes = ()
        self.scene = torch.tensor([[PARK]], dtype=torch.float32)
        super().__init__(ckpt, heading_hold=heading_hold)
        self.sensor = self._camera()

    def _camera(self):
        if self.actor.depth_cnn:
            from partymimic.probes import TerrainProbe
            from partymimic.visual_camera import VisualCamera
            return VisualCamera(TerrainProbe(self.robot, "cpu"), resolution=self.actor.vision.resolution)
        return D435(resolution=self.actor.vision.resolution)

    def set_terrain(self, boxes, *, passive_door=False):
        if self.boxes == boxes and self.passive_door == passive_door:
            return
        self._build_plant(boxes, passive_door=passive_door)
        self.passive_door = passive_door
        self.boxes = boxes
        self.scene = torch.tensor(
            [[(*p, *size, 0.0) for p, size in boxes] or [PARK]], dtype=torch.float32
        )
        self.reset()

    def _ground(self):
        # For placement and fall reporting only. The actor never sees the height or the pose.
        x, y = self.data.qpos[:2]
        return max(
            (
                z + hz
                for (cx, cy, z), (hx, hy, hz) in self.boxes
                if cx - hx <= x < cx + hx and abs(y - cy) <= hy
            ),
            default=0.0,
        )

    def reset(self):
        super().reset()
        self.data.qpos[2] += self._ground()
        mj.mj_forward(self.model, self.data)
        self.goal_world = self.data.qpos[:2].copy() if self.actor.depth_goal_xy else None
        self._pending = self.image = self._capture = None
        self.exposures = []
        self.lag_rng = np.random.default_rng(0)
        self.mm_reset = True

    def _load_reference(self):
        from partymimic.networks import RunningNorm, mlp

        path = self.checkpoint
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if "enc.0.weight" not in ck["pi"]:
            path = path.with_name(f"ckpt_{self.actor.iteration:06d}.pt")
            if not path.is_file():
                raise ValueError("Need full training checkpoint with reference encoder")
            ck = torch.load(path, map_location="cpu", weights_only=True)
        state, args = ck["pi"], ck["args"]
        if ck.get("iteration") != self.actor.iteration or any(
            not torch.equal(state[k], v) for k, v in self.actor.state_dict().items()
        ):
            raise ValueError("Reference and depth weights do not match")
        self.goal_frames = args["goal_frames"]
        if not 1 <= self.goal_frames <= 10 or args["ref_enc"] != "mlp":
            raise ValueError("Expected 1..10 T3 joint goals and MLP reference encoder")
        dim = state["enc.0.weight"].shape[1]
        net = torch.nn.ModuleDict(
            {
                "goal_norm": RunningNorm(dim),
                "enc": mlp(dim, [int(x) for x in args["enc_hidden"].split(",")], 32),
            }
        )
        net.load_state_dict({k: state[k] for k in net.state_dict()})
        self.reference = net.eval()

    def prepare_reference(self, connect):
        if self.reference is None:
            self._load_reference()
        self.mm_world = connect()

    def toggle_encoder(self, connect):
        self.reference_error = ""
        if self.reference_active:
            self.reference_active = False
            return
        self.prepare_reference(connect)
        self.mm_reset = True
        self.reference_active = True

    def __call__(self, pad, reset=False):
        self.mm_pad = pad
        pose, ctl = super().__call__(pad, reset)
        if self.reference_active:
            ctl = (*self.mm_control[:7], self.stopped)
        return pose, ctl

    def _track(self, history):
        from partymimic.motion import joint_window_goal

        if self.mm_reset:
            q = self.data.qpos
            self.mm_world.anchor_at((q[0], q[1], np.rad2deg(heading(q))))
        pad = (0.0,) * 7 if self.stopped else self.mm_pad
        window, self.mm_control = self.mm_world.step(pad, reset=self.mm_reset)
        self.mm_reset = False
        w = torch.as_tensor(
            window[: self.goal_frames + 2], dtype=torch.float32
        ).unsqueeze(0)
        goal = joint_window_goal(w[..., 7:], w[..., :7])
        z = torch.tanh(self.reference.enc(self.reference.goal_norm(goal)))
        h = self.actor.obs_norm(history).flatten(1)
        return self.actor.dec(torch.cat((z, h), dim=1))

    @property
    def fallen(self):
        if self.boxes == stairs("box58"):
            # V4 goes nearly horizontal on hand support and crouches on landing.
            # Use a low pelvis warning near the obstacle, not the walking tilt limit.
            x, y, z = self.data.qpos[:3]
            (cx, cy, _), (hx, hy, _) = self.boxes[0]
            if abs(x-cx) <= hx + .75 and abs(y-cy) <= hy:
                return z - self._ground() < .30
        return super().fallen or self.data.qpos[2] - self._ground() < 0.49

    def _sense(self, pos, rotation):
        if self.passive_door:
            from partymimic.door import boxes
            self.scene = boxes(pos.new_tensor([self.data.qpos[-1]]))
        if self.actor.depth_zero_terrain:
            depth = pos.new_zeros((1, *self.sensor.shape))
        elif self.actor.depth_cnn:
            q = torch.tensor(self.data.qpos[7:34], dtype=torch.float32)
            depth = self.sensor.exposure(pos[None], rotation[None], q[None], self.scene)
        else:
            depth = self.sensor.render(pos[None], rotation[None], self.scene)
        return depth, (pos + rotation @ self.sensor.offset, rotation)

    def _infer(self, history, command, rotation):
        sample = self._sense(
            torch.tensor(self.data.qpos[:3], dtype=torch.float32),
            torch.tensor(rotation, dtype=torch.float32),
        )
        if self.actor.depth_cnn:
            self.exposures = (self.exposures + [sample])[-5:]
            lag = int(self.lag_rng.integers(3,5))
            self.image, self._capture = self.exposures[max(0,len(self.exposures)-1-lag)]
        else:
            self.image, self._capture = self._pending or sample
            self._pending = sample
        if self.reference_active:
            try:
                return self._track(history)
            except (RuntimeError, OSError, ValueError) as exc:
                self.reference_active = False
                self.reference_error = "Perceptive MM failed, using depth"
                print(self.reference_error, exc, flush=True)
        if self.goal_world is not None:
            pos = self.data.qpos[:3]
            yaw = heading(self.data.qpos)
            c, s = np.cos(yaw), np.sin(yaw)
            forward, left = command[0, :2].numpy()
            if self.stopped:
                self.goal_world[:] = pos[:2]
            elif forward or left:
                self.goal_world += CONTROL_DT * np.array([c * forward - s * left, s * forward + c * left])
                # Limit how far a held stick can move the goal ahead of the robot.
                # A stationary stick leaves a mouse-selected goal at its world coordinate.
                delta = self.goal_world - pos[:2]
                distance = np.linalg.norm(delta)
                if distance > 2.0:
                    self.goal_world[:] = pos[:2] + delta * (2.0 / distance)
            state = (torch.as_tensor(pos[None], dtype=torch.float32),
                     torch.as_tensor(rotation[None], dtype=torch.float32))
            command = encode_xy(state, torch.as_tensor(self.goal_world[None], dtype=torch.float32), .3)
        elif self.actor.depth_terrain_cmd:
            # Play supplies the selected task mode, constant throughout the flight.
            command = torch.cat(
                (command, command.new_full((1, 1), float(bool(self.boxes)))), 1
            )
        return self.actor(history, command, self.image)

    def scan_points(self):
        """Backproject true hits using the exposure pose, not the current moving pelvis."""
        origin, rotation = self._capture
        depth = self.image.reshape(-1)
        valid = (depth > getattr(self.sensor,"near",NEAR)) & (depth < getattr(self.sensor,"far",FAR))
        rays = self.sensor.rays[valid] @ rotation.T
        xyz = origin + rays * depth[valid, None]
        return xyz.numpy(), depth[valid].numpy()

    def switch(self, path):
        actor = self.actor_type.load(path)
        if actor.hist != self.actor.hist:
            raise ValueError("Both demo actors must use the same history length")
        self.checkpoint = Path(path)
        self.reference = None
        self.reference_active = False
        self.reference_error = ""
        self.actor = actor
        self.sensor = self._camera()
        self.reset()


def drive_time(speed, seconds=None):
    """Open-loop time limit in seconds, shared by the viewer and ablation trials."""
    return seconds if seconds is not None else 8.0 / speed


def depth_pad(frame, speed, seconds=None, settle=1.0):
    """Open-loop joystick demo. A fixed forward command followed by a neutral hold."""
    seconds = drive_time(speed, seconds)
    if frame < round(50 * settle) or frame >= round(50 * (settle + seconds)):
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)
    return (0.0, min(speed / 0.8, 1.0), 0.0, 0.0, max(0.0, (speed - 0.8) / 1.2), 0.0, 0)
