"""T3 command/pose pairing, branch isolation and reference-free deployment."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from partymimic.dr import XiLayout
from partymimic.env import PHYSICS_DT
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP
from partymimic.motion import MotionLib
from partymimic.robot import get_robot
from partymimic.sensing import ObsPipeline
from partymimic.velocity import JointVelocityPolicy, VelocityActor


class VelocityTest(unittest.TestCase):
    def test_command_order_and_validation(self):
        robot = get_robot("t3_27dof")
        kin = Kinematics(robot, "cpu")
        with tempfile.TemporaryDirectory() as tmp:

            def write(name, n, cmd=None, fps=50):
                extra = {"velocity_command": cmd} if cmd is not None else {}
                np.savez(
                    Path(tmp) / name,
                    joint_names=robot.joint_names,
                    fps=fps,
                    body_pos_w=np.zeros((n, 1, 3)),
                    body_quat_w=np.tile([1.0, 0.0, 0.0, 0.0], (n, 1, 1)),
                    joint_pos=np.zeros((n, 27)),
                    **extra,
                )

            a = np.arange(9, dtype=np.float32).reshape(3, 3)
            b = -np.arange(12, dtype=np.float32).reshape(4, 3)
            write("z", 4, b)
            write("a", 3, a)
            motion = MotionLib.from_dir(tmp, robot, kin, "cpu")
            motion.load_velocity_commands(tmp)
            np.testing.assert_array_equal(motion.velocity_command, np.vstack([a, b]))
            for bad in (None, b[:-1], b[:, :2], b.astype(np.float64), b * np.nan):
                write("z", 4, bad)
                with self.assertRaisesRegex(ValueError, "velocity_command"):
                    motion.load_velocity_commands(tmp)
            write("z", 4, b, 30)
            with self.assertRaisesRegex(ValueError, "50 Hz"):
                motion.load_velocity_commands(tmp)
            layout = XiLayout(robot, "cpu")
            mdp = MDP(kin, motion, torch.zeros(27), layout.dim, proprio_only=True)
            self.assertEqual(mdp.obs_dim, 87)
            # Out-of-range f would crash if the observation touched a reference.
            state = motion.ref_state(torch.tensor([0, 1]))
            inputs = (state, torch.randn(2, 27), torch.rand(2, layout.dim), torch.tensor([100, 200]))
            o = mdp.obs(*inputs)
            self.assertEqual(mdp.add_noise(o).shape, (2, 87))
            torch.testing.assert_close(o[:, 57:60], torch.tensor([[0.0, 0.0, -1.0]]).expand(2, 3))
            pipeline = ObsPipeline(robot, mdp, layout, "cpu", PHYSICS_DT)
            torch.testing.assert_close(pipeline.raw_obs({}, *inputs), o)
            self.assertEqual(pipeline.group.shape, (87,))
            torch.testing.assert_close(o[:, -27:], inputs[1])

    def test_alignment_and_deploy(self):
        torch.manual_seed(17)
        pi = JointVelocityPolicy(87, 69, 27, hist=3, enc_hidden=[32], dec_hidden=[128, 64])
        h = torch.randn(8, 3, 87, requires_grad=True)
        cmd = torch.randn(8, 3, requires_grad=True)
        goal = torch.randn(8, 69, requires_grad=True)
        pi.obs_norm.update(h)
        action, loss = pi.mixed(h, pi.encode(goal), cmd, align=True)
        loss.backward(retain_graph=True)
        self.assertTrue(all(x.grad is None for x in (h, cmd, goal, *pi.dec.parameters(), *pi.enc.parameters())))
        self.assertTrue(all(p.grad is not None and p.grad.abs().sum() > 0 for p in pi.velocity_enc.parameters()))
        pi.zero_grad(set_to_none=True)
        action.square().sum().backward()
        for net in (pi.dec, pi.velocity_enc, pi.enc):
            self.assertTrue(all(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters()))
        self.assertTrue(cmd.grad[4:].abs().sum() > 0)
        self.assertFalse(cmd.grad[:4].any())
        self.assertFalse(goal.grad[4:].any())
        with torch.no_grad():
            # Even NaN in the command branch's privileged goal cannot affect its actions.
            goal[4:] = torch.nan
            again, _ = pi.mixed(h, pi.encode(goal), cmd)
            torch.testing.assert_close(again, action)
            torch.testing.assert_close(pi.mixed(h, pi.encode(goal[:4]), cmd)[0], action)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "policy.pt"
                cfg = {"robot": "t3_27dof", "velocity": True, "dec_hidden": "128,64", "hist": 3}
                torch.save({"args": cfg, "pi": pi.state_dict()}, path)
                actor = VelocityActor.load(path)
                torch.testing.assert_close(actor(h[4:], cmd[4:]), action[4:])
                self.assertFalse(hasattr(actor, "enc"))
                cfg["velocity"] = False
                torch.save({"args": cfg, "pi": pi.state_dict()}, path)
                with self.assertRaisesRegex(ValueError, "velocity"):
                    VelocityActor.load(path)

    def test_standalone_export(self):
        import onnx

        from tools.export_velocity import export

        with tempfile.TemporaryDirectory() as tmp:
            source, dst = Path(tmp) / "source.pt", Path(tmp) / "demo.pt"
            pi = JointVelocityPolicy(87, 69, 27, hist=3, enc_hidden=[32], dec_hidden=[32])
            cfg = {
                "robot": "t3_27dof",
                "velocity": True,
                "dec_hidden": "32",
                "hist": 3,
                "motion_dir": "no_such_directory",
            }
            torch.save({"args": cfg, "pi": pi.state_dict(), "iteration": 11, "wm": {}, "critic": {}}, source)
            with self.assertRaises(ValueError):
                export(source, source)
            export(source, dst, onnx=True)
            checkpoint = torch.load(dst, weights_only=True)
            self.assertEqual(set(checkpoint), {"args", "pi", "iteration"})
            self.assertNotIn("motion_dir", checkpoint["args"])
            self.assertTrue(all(k.startswith(("velocity_enc.", "obs_norm.", "dec.")) for k in checkpoint["pi"]))
            spec = json.loads(dst.with_suffix(".json").read_text())
            self.assertEqual(spec["joints"], list(get_robot("t3_27dof").joint_names))
            graph = onnx.load(dst.with_suffix(".onnx")).graph
            self.assertEqual([x.name for x in graph.input], ["proprio_history", "velocity_command"])
            self.assertEqual([x.name for x in graph.output], ["action"])
            self.assertFalse(any(x.name.startswith(("enc.", "goal_norm.")) for x in graph.initializer))


if __name__ == "__main__":
    unittest.main()
