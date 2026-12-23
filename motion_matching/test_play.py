"""End-to-end live input tests without a display or physical joystick."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import glfw as gl
import mujoco as mj
import numpy as np
import play


def pad(x=0., y=0., u=0., v=0., lt=-1., pressed=()):
    return SimpleNamespace(axes=[x, y, u, v, lt, -1.], buttons=[i in pressed for i in range(15)])


class PlayTest(unittest.TestCase):
    def test_latest_velocity_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for name in ("demo.pt", "ckpt_990000.pt.tmp", "ckpt_final.pt", "ckpt_100000.pt.sha256"):
                (directory/name).write_bytes(b"ignored")
            (directory/"ckpt_900000.pt").touch()
            self.assertIsNone(play.latest_velocity_checkpoint(directory))
            for name in ("ckpt_8000.pt", "ckpt_014000.pt", "ckpt_2000.pt"):
                (directory/name).write_bytes(b"policy")
            self.assertEqual(play.latest_velocity_checkpoint(directory), directory/"ckpt_014000.pt")

    def test_velocity_pad_demo_and_takeover(self):
        from velocity_policy import pad_command

        for state, expected in [
            (pad(y=-1), (.8, 0., 0.)), (pad(y=1, lt=1), (-1.5, 0., 0.)),
            (pad(x=-1), (0., .55, 0.)), (pad(x=1, lt=1), (0., -1., 0.)),
            (pad(u=-1, lt=1), (0., 0., .55)), (pad(y=-1, u=1, lt=1), (2., 0., -1.5)),
        ]:
            np.testing.assert_allclose(pad_command(play.controls(set(), state)), expected)
        auto = play.AutoPad(None, enabled=True, velocity=True)
        with patch.object(play.random_pad, "session", side_effect=AssertionError("MM pad invoked")):
            demo = [pad_command(auto.sample(play.NEUTRAL, 0, False)) for _ in range(19*50)]
            np.testing.assert_allclose(demo[0], [0., 0., 0.])
            np.testing.assert_allclose(demo[50], [.8, 0., 0.])
            np.testing.assert_allclose(demo[200], [.8, 0., .55])
            np.testing.assert_allclose(demo[-1], [0., 0., 0.])
            manual = play.controls(set(), pad(x=.5))
            self.assertEqual(auto.sample(manual, 0, False), manual)
            self.assertFalse(auto.enabled)

    def test_velocity_physics_stop_and_reset(self):
        import torch
        from velocity_policy import VelocityActor, VelocityStep

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"actor.pt"
            cfg = {"robot": "t3_27dof", "velocity": True, "dec_hidden": "32", "hist": 3}
            actor = VelocityActor(3, [32])
            torch.save({"pi": actor.state_dict(), "args": cfg}, path)
            step = VelocityStep(path)
        step.spawn = (2., -3., 90.)
        fwd = play.controls({gl.KEY_W})
        pose, ctl = step(fwd, reset=True)
        np.testing.assert_allclose(pose[:2], step.spawn[:2], atol=.01)
        self.assertAlmostEqual(ctl[0], .08)
        np.testing.assert_array_equal(step.history[0], step.history[-1])
        np.testing.assert_allclose(step.history[-1, 57:60], [0., 0., -1.])
        for keys, stopped in [({gl.KEY_SPACE}, True), ({gl.KEY_W}, True),
                              ({gl.KEY_W, gl.KEY_ENTER}, True), ({gl.KEY_ENTER}, False)]:
            _, control = step(play.controls(keys))
            self.assertEqual(control[-1], stopped)
            self.assertAlmostEqual(control[0], 0.)
        np.testing.assert_array_equal(step(fwd, reset=True)[0], pose)
        self.assertIsNone(step.heading_hold)
        np.testing.assert_array_equal(step.command, step.actor_command)
        step.toggle_heading_hold()
        step.heading_hold.drift = .2
        step.reset()
        self.assertEqual(step.heading_hold.drift, 0.)
        step.toggle_heading_hold()
        self.assertIsNone(step.heading_hold)
        for bad in (0., [1., 0.], [1., np.nan, 0.]):
            with self.assertRaises(ValueError):
                step.advance(bad)
        with self.assertRaises(ValueError):
            step.set_terrain([1])

    def test_heading_hold_only_assists_straight_translation(self):
        from velocity_policy import HeadingHold

        hold = HeadingHold()
        walking = np.array([.8, 0., 0.], np.float32)
        obs = np.zeros(87, np.float32)
        obs[56], obs[59] = .5, -1.
        for _ in range(150):
            inputs = hold.correct(walking, obs)
        np.testing.assert_allclose(inputs, [.8, 0., -.25])
        np.testing.assert_allclose(walking, [.8, 0., 0.])
        turning = np.array([.8, 0., .2], np.float32)
        np.testing.assert_array_equal(hold.correct(turning, obs), turning)
        self.assertEqual(hold.drift, 0.)
        obs[56] = -.5
        self.assertGreater(hold.correct(walking, obs)[2], 0.)
        np.testing.assert_array_equal(hold.correct(np.zeros(3), obs), np.zeros(3))
        self.assertEqual(hold.filtered, 0.)

    def test_random_pad_and_takeover(self):
        cfg = json.loads((play.HERE/"flat.json").read_text())
        auto = play.AutoPad(cfg, enabled=True)
        expected, _ = play.random_pad.session(cfg, 0)
        actual = [auto.sample(play.NEUTRAL, 0, False) for _ in expected]
        np.testing.assert_array_equal(actual, expected)
        auto.sample(play.NEUTRAL, 2, False)
        self.assertEqual(auto.index, 1)
        self.assertEqual(auto.sample(play.NEUTRAL, 2, False)[6], play.MODE)
        for manual in (play.controls({gl.KEY_W}), play.controls(set(), pad(x=.6)),
                       play.controls({gl.KEY_SPACE})):
            self.assertTrue(auto.enabled)
            self.assertEqual(auto.sample(manual, 0, False), manual)
            self.assertFalse(auto.enabled)
            self.assertEqual(auto.sample(play.NEUTRAL, 0, False), play.NEUTRAL)
            auto.toggle()
        auto.reset()
        np.testing.assert_array_equal([auto.sample(play.NEUTRAL, 0, False) for _ in range(100)], expected[:100])

    def test_keyboard_and_gamepad(self):
        for keys, state in [
            ({gl.KEY_W, gl.KEY_LEFT_SHIFT}, pad(y=-1, lt=1)),
            ({gl.KEY_S}, pad(y=1)), ({gl.KEY_A}, pad(x=-1)), ({gl.KEY_D}, pad(x=1)),
            ({gl.KEY_Q}, pad(u=-1)), ({gl.KEY_E}, pad(u=1)),
            ({gl.KEY_LEFT}, pad(u=-1, pressed=[gl.GAMEPAD_BUTTON_RIGHT_THUMB])),
            ({gl.KEY_Y}, pad(pressed=[gl.GAMEPAD_BUTTON_Y])),
            ({gl.KEY_SPACE}, pad(pressed=[gl.GAMEPAD_BUTTON_A])),
            ({gl.KEY_ENTER}, pad(pressed=[gl.GAMEPAD_BUTTON_START])),
        ]:
            self.assertEqual(play.controls(keys), play.controls(set(), state))
        self.assertEqual(play.controls(set(), pad(.03, -.04, .05)), play.NEUTRAL)

    def test_continuity_reset_and_offline_equivalence(self):
        model = mj.MjModel.from_xml_path(str(play.MJCF))
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp)/"sample"
            subprocess.run([sys.executable, play.HERE/"flat.py", "--config", self.config(tmp),
                            "--out", dst], check=True)
            with np.load(next((dst/"inputs").glob("*.npz"))) as recorded:
                commands, expected = recorded["pad"], recorded["control"]
            with np.load(next((dst/"clips").glob("*.npz"))) as clip:
                joints = clip["joint_pos"]
                positions = clip["body_pos_w"][:, 0]
                quats = clip["body_quat_w"][:, 0]
        with play.runtime(model, play.PACKAGES/play.DEFAULT) as step:
            auto = play.AutoPad(json.loads((play.HERE/"flat.json").read_text()), enabled=True)
            control = np.zeros(8)
            frames, controls = [], []
            for _ in commands:
                pose, control = step(auto.sample(play.NEUTRAL, control[3], control[7]))
                frames.append(pose)
                controls.append(control)
            actual = np.array(frames)
            np.testing.assert_array_equal(np.array(controls)[:, :7], expected)
            np.testing.assert_allclose(actual[:, 7:], joints, atol=1e-6)
            np.testing.assert_allclose(actual[:, :3], positions, atol=1e-6)
            np.testing.assert_allclose(abs((actual[:, 3:7]*quats).sum(axis=1)), 1, atol=1e-6)
            np.testing.assert_array_equal(step(commands[0], reset=True)[0], frames[0])
            for keys, count, stopped in [({gl.KEY_W}, 40, 0), ({gl.KEY_SPACE}, 5, 1),
                                         (set(), 30, 1), ({gl.KEY_ENTER}, 5, 0), (set(), 20, 0)]:
                for _ in range(count):
                    _, control = step(play.controls(keys))
                self.assertEqual(control[7], stopped)

    def test_per_tick_forecast_replay_and_causality(self):
        model = mj.MjModel.from_xml_path(str(play.MJCF))
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp)/"base", Path(tmp)/"issued"
            config = self.config(tmp)
            subprocess.run([sys.executable, play.HERE/"flat.py", "--out", src, "--config", config], check=True)
            subprocess.run([sys.executable, play.HERE/"flat.py", "--out", dst, "--replay-from", src,
                            "--motion-format", "motion_matching", "--mm-precision", "fp32"], check=True)
            with np.load(next((dst/"inputs").glob("*.npz"))) as inputs:
                pad = inputs["pad"]
            with np.load(next((dst/"clips").glob("*.npz"))) as clip:
                future = clip["mm_future"]
                self.assertEqual(future.shape, (len(pad), 11, 34))
                self.assertEqual(clip["motion_format"].item(), "motion_matching")
                self.assertEqual(clip["mm_version"].item(), 1)
        delta = np.linalg.norm(future[:-1, 9, :2] - future[1:, 8, :2], axis=1)
        self.assertGreater(float(delta.max()), .001)
        with play.runtime(model, play.PACKAGES/play.DEFAULT, windows=True) as step:
            # Request each tick before sending the next input. Even the last forecast must agree.
            issued = np.stack([step(sample)[0][1:] for sample in pad])
            np.testing.assert_allclose(issued[..., :3], future[..., :3], atol=1e-6)
            np.testing.assert_allclose(issued[..., 7:], future[..., 7:], atol=1e-6)
            np.testing.assert_allclose(abs((issued[..., 3:7]*future[..., 3:7]).sum(-1)), 1, atol=1e-6)
            np.testing.assert_array_equal(step(pad[0], reset=True)[0][1:], issued[0])

    @staticmethod
    def config(tmp):
        cfg = json.loads((play.HERE/"flat.json").read_text())
        cfg.update(clips=1, workers=1)
        path = Path(tmp)/"cfg.json"
        path.write_text(json.dumps(cfg))
        return path


if __name__ == "__main__":
    unittest.main()
