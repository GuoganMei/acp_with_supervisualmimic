"""D435 deployment, viewer controls and straight-only F11 data checks."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import play
import torch
from depth_policy import DepthActor, DepthStep, depth_pad
from depth_stairs_data import local_flight, pad_for
from play_world import World, stairs
from velocity_policy import pad_command

from tools.data.audit_depth_stairs import audit
from tools.eval_depth import EvaluationStep


class DepthPlayTest(unittest.TestCase):
    def test_local_and_dlc_checkpoints_stay_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for group in ("B", "local", "C", "pilot"):
                d = root / group
                d.mkdir()
                (d / "demo.pt").write_bytes(b"model")
                (d / "ckpt_000600.pt.part").write_bytes(b"incomplete")
                (d / "ckpt_000500.pt").touch()
            (root / "C/ckpt_000250.pt").write_bytes(b"snapshot")
            models = play.depth_checkpoints(root)
            self.assertEqual(list(models), ["local", "B", "C"])
            self.assertEqual(models["local"], root / "local/demo.pt")
            self.assertEqual(
                play.depth_checkpoints(root, latest=True),
                {"C": root / "C/ckpt_000250.pt"},
            )

    def test_delayed_depth_and_contacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "actor.pt"
            cfg = {
                "robot": "t3_27dof",
                "velocity": True,
                "depth": True,
                "hist": 3,
                "dec_hidden": "32",
            }
            actor = DepthActor(3, [32])
            torch.save({"pi": actor.state_dict(), "args": cfg}, ckpt)
            step = DepthStep(ckpt)
            step.switch(ckpt)
            diagnostic = EvaluationStep(ckpt)
        expected, _ = step(play.NEUTRAL)
        diagnostic.set_action_noise(0.0, 3)
        q, _ = diagnostic(play.NEUTRAL)
        np.testing.assert_array_equal(q, expected)
        diagnostic.set_action_noise(0.06, 3)
        q1, _ = diagnostic(play.NEUTRAL, reset=True)
        diagnostic.set_action_noise(0.06, 3)
        q2, _ = diagnostic(play.NEUTRAL, reset=True)
        np.testing.assert_array_equal(q1, q2)
        self.assertFalse(np.array_equal(q1, expected))
        world = World(step)
        world.configure("box58", (0, 0, 0))
        np.testing.assert_allclose(step.model.geom("step_0").size, [.4575, .8, .29])
        np.testing.assert_allclose(step.model.geom("step_0").pos, [2.0575, 0, .29])
        np.testing.assert_allclose(world.height(np.array([1.59, 1.61, 2.51, 2.52]), 0), [0, .58, .58, 0])
        np.testing.assert_allclose(
            world.height(2., np.array([-.81, -.79, .79, .81])), [0, .58, .58, 0]
        )
        # Check the D435 at the center of the training box.
        step.spawn = (.95, 0., 0.)
        step(play.NEUTRAL, reset=True)
        self.assertAlmostEqual(float(step.scan_points()[0][:, 2].max()), .58, places=4)
        step.data.qpos[:3] = [2., 0., 1.06]
        self.assertFalse(step.fallen)
        step.data.qpos[2] = .75
        self.assertTrue(step.fallen)
        step.spawn = (0., 0., 0.)
        world.configure("up15", (0, 0, 0))
        self.assertEqual(len(step.boxes), 6)
        with patch.object(play, "runtime", side_effect=AssertionError("MM dependency")):
            step(play.NEUTRAL, reset=True)
            first = step.image.clone()
            xyz, depth = step.scan_points()
            self.assertTrue(np.isfinite(xyz).all())
            self.assertTrue(np.all(depth > 0))
            self.assertAlmostEqual(float(xyz[:, 2].min()), 0.0, places=4)
            self.assertGreater(float(xyz[:, 2].max()), 0.1)
            step.data.qpos[0] += 0.15
            step(play.NEUTRAL)
            torch.testing.assert_close(first, step.image, rtol=0, atol=0)
            np.testing.assert_array_equal(xyz, step.scan_points()[0])
            step(play.NEUTRAL)
            self.assertFalse(torch.equal(step.image, first))
            step(play.NEUTRAL, reset=True)
            torch.testing.assert_close(first, step.image, rtol=0, atol=0)
        step.spawn = (4.5, 0.0, 0.0)
        step.reset()
        self.assertGreater(step.data.qpos[2], 1.65)
        self.assertFalse(step.fallen)
        world.configure("flat", (0, 0, 0))
        self.assertFalse(step.boxes)
        self.assertLess(step.data.qpos[2], 0.9)

    def test_hot_switch_preserves_state_and_stops_mm_calls(self):
        from partymimic.depth import JointDepthPolicy

        pi = JointDepthPolicy(87, 690, 27, hist=3, enc_hidden=[32], dec_hidden=[32])
        args = {
            "robot": "t3_27dof",
            "depth": True,
            "hist": 3,
            "goal_frames": 10,
            "ref_enc": "mlp",
            "enc_hidden": "32",
            "dec_hidden": "32",
        }
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ckpt_000001.pt"
            torch.save({"pi": pi.state_dict(), "args": args, "iteration": 1}, ckpt)
            step = DepthStep(ckpt)
            world = World(step)
            resets = []

            def native(pad, reset):
                resets.append(reset)
                return np.tile(step.data.qpos, (12, 1)), np.zeros(8)

            world.native = native
            step(play.NEUTRAL)
            for active in [True, False, True, False]:
                state = step.data.qpos.copy(), step.history.copy(), step.data.time
                step.toggle_encoder(lambda: world)
                np.testing.assert_array_equal(state[0], step.data.qpos)
                np.testing.assert_array_equal(state[1], step.history)
                self.assertEqual(state[2], step.data.time)
                step(play.NEUTRAL)
                step(play.NEUTRAL)
                self.assertEqual(step.reference_active, active)
            self.assertEqual(resets, [True, False, True, False])

    def test_panel_and_manual_takeover(self):
        args = SimpleNamespace(
            mm_mode="depth",
            spawn=(0, 0, 0),
            terrain="up15",
            ckpt=Path("a.pt"),
            group="A",
            depth_models={
                "A": Path("a.pt"),
                "B": Path("b.pt"),
                "C": Path("c.pt"),
                "local": Path("test.pt"),
            },
        )
        auto = play.AutoPad(None, True, depth_pad=depth_pad, speed=1.25)
        panel = play.Panel(args, auto)
        panel.recorder = play.Recorder(args.ckpt, 50)
        self.assertTrue(panel.show_points and panel.show_depth)
        panel.paint(False, True)
        buttons = {a for _, a in panel.actions}
        self.assertTrue({"encoder_depth", "encoder_ref"} <= buttons)
        self.assertIn("C", buttons)
        self.assertIn("local", buttons)
        self.assertTrue(
            {
                "A",
                "B",
                "points",
                "depth_image",
                "speed_plot",
                "box58",
                "up10",
                "up15",
                "up18",
                "flat",
            }
            <= buttons
        )
        self.assertTrue(
            buttons.isdisjoint(
                {"ordinary", "perceptive", "reference", "bridge", "down15"}
            )
        )
        self.assertEqual(auto.sample(play.NEUTRAL, 0, False), play.NEUTRAL)
        auto.frame = 50
        np.testing.assert_allclose(
            pad_command(auto.sample(play.NEUTRAL, 0, False)), [1.25, 0, 0]
        )
        manual = play.controls({play.gl.KEY_W, play.gl.KEY_E})
        self.assertEqual(auto.sample(manual, 0, False), manual)
        self.assertFalse(auto.enabled)

    def test_no_detours_and_real_support(self):
        # Synthetic samples traverse the whole flight and pause on every step.
        boxes = [
            [x, y, z, hx, hy, hz, 0.0] for (x, y, z), (hx, hy, hz) in stairs("up15")
        ]
        x = np.repeat([1.2, 1.76, 2.08, 2.4, 2.72, 3.04, 3.7], 10)
        pos = np.column_stack(
            (x, np.zeros_like(x), np.repeat(np.arange(7) * 0.15 + 0.82, 10))
        )
        foot = np.tile(pos[:, None, None, :], (1, 2, 3, 1))
        foot[..., 2] -= 0.82
        self.assertEqual(audit(pos, foot, boxes), "pass")
        edge = pos.copy()
        edge[25:35, 1] = 0.5
        self.assertEqual(audit(edge, foot, boxes), "edge")
        outside = foot.copy()
        outside[20, 0, :, 1] = 1.6
        self.assertEqual(audit(pos, outside, boxes), "foot_outside")
        airborne = foot.copy()
        airborne[10:60, :, :, 2] += 0.12
        self.assertEqual(audit(pos, airborne, boxes), "no_step_support")
        airborne = foot.copy()
        airborne[60:, :, :, 2] += 0.12
        self.assertEqual(audit(pos, airborne, boxes), "missed_landing")
        # A forward trajectory can face world -Y. It must still pass exactly the same tests.
        rotated = [[y, -x, z, hy, hx, hz, 0.0] for x, y, z, hx, hy, hz, _ in boxes]
        rot = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        self.assertEqual(audit(pos @ rot, foot @ rot, rotated), "pass")
        a, _, _ = local_flight(boxes, 1.4)
        b, _, _ = local_flight(rotated, 1.4)
        np.testing.assert_allclose(a, b)

    def test_f11_is_straight_and_varied(self):
        rng = np.random.default_rng(19)
        pads = np.array(
            [pad_for(i, attempt, rng) for i in range(144) for attempt in range(3)]
        )
        self.assertTrue(np.all((pads[:, 1] > 0) & (pads[:, 1] <= 1)))
        self.assertFalse(pads[:, [0, 2, 3, 5, 6]].any())
        self.assertLess(pads[:, 1].min(), 0.23)
        self.assertGreater(pads[:, 4].max(), 0.97)
        self.assertTrue((pads[pads[:, 4] > 0, 1] == 1).all())
