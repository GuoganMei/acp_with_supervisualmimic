"""Passive door model, moving D435 exposures, and reset isolation."""

import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch
import mujoco as mj
import numpy as np
import torch

from partymimic import door, terrain
from partymimic.robot import get_robot


class TestDoor(unittest.TestCase):
    def test_physics(self):
        for degree in [False, True]:
            spec = mj.MjSpec()
            spec.compiler.degree = degree
            door.add_to_spec(spec)
            m = spec.compile()
            d = mj.MjData(m)
            np.testing.assert_allclose(m.jnt_range[0], [0.0, 1.7])
            np.testing.assert_allclose(m.dof_M0, [2.128562605])
            self.assertEqual(m.nu, 0)
            for a in [0.0, 0.55, 1.1, 1.7]:
                d.qpos[0] = a
                mj.mj_forward(m, d)
                expected = door.boxes(torch.tensor(a))
                np.testing.assert_allclose(
                    d.geom_xpos, expected[:, :3].numpy(), atol=1e-6
                )
            mj.mj_step(m, d, nstep=500)
            self.assertTrue(0 < d.qpos[0] < 1.7 and d.qvel[0] < 0)

    def test_camera_timing(self):
        from partymimic.visual_camera import VisualCamera
        from partymimic.probes import TerrainProbe

        cam = VisualCamera(
            TerrainProbe(get_robot("t3_27dof"), "cpu", box_count=2), resolution="48x32"
        )
        feed = torch.zeros(2, 5, 53)
        feed[:, :, -14:] = door.boxes(torch.arange(5) * 0.25).flatten(-2)
        with (
            patch("torch.randint", return_value=torch.tensor([3, 4])),
            patch.object(cam, "_render") as render,
        ):
            cam.read_calibrated(feed, torch.zeros(2, terrain.XI_DIM), None)
            torch.testing.assert_close(
                render.call_args.args[3], door.boxes(torch.tensor([0.25, 0.0]))
            )

    def test_rollout(self):
        xi = torch.tensor(
            [[terrain.PARK] * 16, [*door.CLOSED, *[terrain.PARK] * 14]]
        ).flatten(-2)
        xi = door.context(xi, torch.tensor([0.0, 0.65]), torch.zeros(2))
        impulse = torch.ones(2, requires_grad=True)
        a, v = door.predict(xi, impulse)
        y = door.context(xi, a, v)
        y[:, 0].sum().backward()
        self.assertEqual(impulse.grad[0], 0)
        self.assertGreater(impulse.grad[1], 0)
        torch.testing.assert_close(y[0], xi[0])
        torch.testing.assert_close(door.predict(terrain.mirror(xi), impulse)[1], v)

    @unittest.skipUnless(
        torch.cuda.is_available() and os.getenv("PM_DOOR_TEST_DIR"),
        "needs CUDA and door data",
    )
    @torch.no_grad()
    def test_gpu_hinge(self):
        from partymimic.dr import XiLayout
        from partymimic.env import TrackingSim, make_sim
        from partymimic.kinematics import Kinematics
        from partymimic.mdp import MDP
        from partymimic.motion import MotionLib, load_npz

        path = Path(os.environ["PM_DOOR_TEST_DIR"])
        mapping = json.loads((path / "terrain.json").read_text())
        names = [
            next(n for n, v in mapping.items() if bool(v) == flag)
            for flag in (False, True)
        ]
        with patch.multiple(terrain, enabled=True, passive_door=True):
            robot = get_robot("t3_27dof")
            dev = "cuda:0"
            kin = Kinematics(robot, dev)
            motion = MotionLib(
                [str(path / (n + ".npz")) for n in names], kin, dev, load_npz
            )
            motion.set_terrain(str(path))
            door.load_reference(motion, path)
            layout = XiLayout(robot, dev)
            mdp = MDP(
                kin,
                motion,
                torch.tensor(robot.default_joint_pos_list(), device=dev),
                layout.dim,
                robot.sensing,
            )
            env = TrackingSim(
                make_sim(robot),
                8,
                robot,
                motion,
                mdp,
                dev,
                reset_noise=False,
                randomize=False,
                terrain_flat_split=True,
            )
            ids = env.all_env_ids
            peak = motion.hinge[:, 0].argmax()
            frames = torch.where(ids < 4, 0, peak)
            env.reset(ids, frames)
            env.refresh()
            d = env.sim.data
            q, v = env.door.q, env.door.v
            torch.testing.assert_close(d.qpos[:, q], motion.hinge[frames, 0])
            torch.testing.assert_close(d.qvel[:, v], motion.hinge[frames, 1])
            self.assertTrue((d.xpos[:4, env.door.body, 0] > 499).all())
            self.assertTrue((d.xpos[4:, env.door.body, 0] < 2.25).all())
            for _ in range(20):
                env.sim.step()
            env.door.sync()
            self.assertTrue((d.qvel[4:, v] < 0).all())
            self.assertTrue((d.qpos[:4, q] == 0).all())
            old = d.qpos[:, q].clone()
            mask = ids % 2 == 1
            env.reset_masked(mask, frames)
            torch.testing.assert_close(
                d.qpos[:, q], torch.where(mask, motion.hinge[frames, 0], old)
            )
            torch.testing.assert_close(
                env.xi[4:, -terrain.XI_DIM : -terrain.XI_DIM + 14],
                door.boxes(d.qpos[4:, q]).flatten(1),
            )

            # Drive only the robot through an actual push. The hinge must respond
            # through contacts on GPU, and stay closed in the parked worlds.
            with np.load(path / (names[1] + ".npz")) as clip:
                idx = np.flatnonzero(clip["door_bar_contact"])[0]
                poses = np.c_[
                    clip["body_pos_w"][:, 0],
                    clip["body_quat_w"][:, 0],
                    clip["joint_pos"],
                ]
            env.reset(
                ids, torch.where(ids < 4, 0, motion.clip_start[1] + int(idx) - 10)
            )
            m = env.sim.mj_model
            self.assertEqual((q, v), (34, 33))
            vel = np.zeros(34)
            angles = []
            for i in range(idx - 10, idx + 120):
                pose = np.r_[poses[i], 0.0].astype(np.float64)
                mj.mj_differentiatePos(m, vel, 0.02, pose, np.r_[poses[i + 1], 0.0])
                for _ in range(4):
                    d.qpos[:, :34] = torch.as_tensor(pose[:34], device=dev)
                    d.qvel[:, :33] = torch.as_tensor(vel[:33], device=dev)
                    d.ctrl[:] = d.qpos[:, 7:34]
                    env.sim.step()
                    mj.mj_integratePos(m, pose, vel, 0.005)
                angles.append(d.qpos[:, q].clone())
            peak = torch.stack(angles).amax(0)
            print("Unactuated GPU hinge peak (rad)", peak.tolist())
            self.assertTrue((peak[:4] == 0).all())
            self.assertTrue(((peak[4:] > 1.15) & (peak[4:] < 1.75)).all())
