from __future__ import annotations

import dataclasses
import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np
import torch

from partymimic.dr import XiLayout
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP
from partymimic.mirror import Mirror
from partymimic.motion import MotionLib
from partymimic.networks import Policy, WorldModel
from partymimic.robot import get_robot
from partymimic.rotations import quat_to_mat


class T3Tests(unittest.TestCase):
    def test_fk_matches_mujoco_and_jacobian_with_fixed_torso(self):
        robot = get_robot("t3_27dof")
        robot = dataclasses.replace(robot, tracked_bodies=(*robot.tracked_bodies, "torso_link"))
        kin = Kinematics(robot, "cpu")
        model = mujoco.MjModel.from_xml_path(robot.mjcf_path)
        rng = np.random.default_rng(42)
        for _ in range(8):
            pos, vel, ang = rng.normal(size=(3, 3))
            quat = rng.normal(size=4)
            quat /= np.linalg.norm(quat)
            q = rng.uniform(kin.q_lo.numpy(), kin.q_hi.numpy())
            qd = rng.normal(size=27)
            rotation = quat_to_mat(torch.tensor(quat, dtype=torch.float32))
            args = [torch.tensor(x, dtype=torch.float32)[None] for x in (pos, vel, ang, q, qd)]
            p, r, v, w = kin.forward(args[0], rotation[None], *args[1:], all_bodies=True)
            data = mujoco.MjData(model)
            data.qpos[:] = np.r_[pos, quat, q]
            data.qvel[:] = np.r_[vel, rotation.numpy().T @ ang, qd]
            mujoco.mj_forward(model, data)
            for i, name in enumerate(kin.body_names):
                body = model.body(name).id
                velocity = np.zeros(6)
                mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, body, velocity, 0)
                np.testing.assert_allclose(p[0, i], data.xpos[body], atol=2e-6)
                np.testing.assert_allclose(r[0, i], data.xmat[body].reshape(3, 3), atol=2e-6)
                np.testing.assert_allclose(v[0, i], velocity[3:], atol=3e-6)
                np.testing.assert_allclose(w[0, i], velocity[:3], atol=3e-6)
            indices = list(range(len(robot.tracked_bodies)))
            relative, orientations = kin.pose(rotation[None], args[-2], indices)
            np.testing.assert_allclose(relative[0], p[0, kin.tracked_idx] - args[0], atol=2e-6)
            np.testing.assert_allclose(orientations[0], r[0, kin.tracked_idx], atol=2e-6)
        joint = args[-2].requires_grad_()
        body = kin.body_names.index("left_wrist_roll_link")
        predicted = kin.forward(args[0], rotation[None], args[1], args[2], joint, args[-1], all_bodies=True)[0]
        weight = torch.tensor([0.3, -0.5, 0.7])
        gradient = torch.autograd.grad((predicted[0, body] * weight).sum(), joint)[0]
        jacobian = np.zeros((3, model.nv))
        mujoco.mj_jacBody(model, data, jacobian, None, model.body("left_wrist_roll_link").id)
        np.testing.assert_allclose(gradient[0], weight.numpy() @ jacobian[:, 6:], atol=2e-6)

    def test_mirror_preserves_t3_geometry(self):
        robot = get_robot("t3_27dof")
        kin = Kinematics(robot, "cpu")
        mirror = Mirror(robot, XiLayout(robot, "cpu").slices, "cpu")
        torch.manual_seed(7)
        state = (torch.randn(4, 3), quat_to_mat(torch.nn.functional.normalize(torch.randn(4, 4), dim=-1)),
                 torch.randn(4, 3), torch.randn(4, 3), torch.randn(4, 27) * 0.2, torch.randn(4, 27))
        original = kin.forward(*state)
        reflected = kin.forward(*mirror.state(state))
        partners = [robot.tracked_bodies.index(n.replace("left_", "@").replace("right_", "left_").replace("@", "right_"))
                    for n in robot.tracked_bodies]
        expected = (original[0][:, partners] @ mirror.M, mirror.M @ original[1][:, partners] @ mirror.M,
                    original[2][:, partners] @ mirror.M, -(original[3][:, partners] @ mirror.M))
        for actual, wanted in zip(reflected, expected, strict=True):
            torch.testing.assert_close(actual, wanted, atol=3e-6, rtol=1e-5)
        q0 = torch.tensor(robot.default_joint_pos_list())
        torch.testing.assert_close(mirror.joints(q0), q0)

    def test_scene_control_parameters_and_joint_order(self):
        from mjlab.scene import Scene
        from partymimic.env import make_scene_cfg
        from partymimic.t3_27dof.t3_27dof_constants import BY_NAME, CONTROL

        robot = get_robot("t3_27dof")
        scene = Scene(make_scene_cfg(robot, 1), device="cpu")
        model = scene.compile()
        self.assertEqual(tuple(scene["robot"].joint_names), robot.joint_names)
        self.assertEqual(model.nu, 27)
        self.assertNotIn("robot/floor", [model.geom(i).name for i in range(model.ngeom)])
        armature_groups = {
            0.038: ("hip_pitch", "hip_roll"),
            0.021: ("hip_yaw", "knee", "waist_yaw"),
            0.014: ("ankle_pitch", "ankle_roll"),
            0.007: ("shoulder", "elbow", "wrist"),
        }
        for name in robot.joint_names:
            j = model.joint("robot/" + name).id
            a = next(i for i in range(model.nu) if model.actuator_trnid[i, 0] == j)
            index = BY_NAME[name]
            self.assertAlmostEqual(model.actuator_gainprm[a, 0], CONTROL["joint_stiffness"][index])
            self.assertAlmostEqual(model.actuator_biasprm[a, 2], -CONTROL["joint_damping"][index])
            np.testing.assert_allclose(model.jnt_actfrcrange[j], [-CONTROL["joint_effort"][index], CONTROL["joint_effort"][index]])
            expected_armature, = (value for value, group in armature_groups.items() if any(key in name for key in group))
            self.assertAlmostEqual(model.dof_armature[model.jnt_dofadr[j]], expected_armature)

    def test_motion_interfaces_and_dynamics_gradients(self):
        robot = get_robot("t3_27dof")
        kin = Kinematics(robot, "cpu")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.npz"
            frames = 59
            joints = np.tile(robot.default_joint_pos_list(), (frames, 1)).astype(np.float32)
            joints[:, 0] += np.sin(np.arange(frames) * 0.04) * 0.05
            np.savez(path, fps=np.array([50.]), joint_pos=joints,
                     body_pos_w=np.tile([0., 0., 0.9], (frames, 1, 1)),
                     body_quat_w=np.tile([1., 0., 0., 0.], (frames, 1, 1)))
            motion = MotionLib.from_dir(directory, robot, kin, "cpu")
            self.assertEqual(motion.num_frames, frames)
            torch.testing.assert_close(motion.q, torch.tensor(joints))
            for interface, error in (("joint", "none"), ("joint", "kp"), ("sparse5", "none")):
                motion.set_interface(interface, robot.tracked_bodies, error)
                layout = XiLayout(robot, "cpu")
                mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list()), layout.dim)
                f = torch.tensor([10, 20])
                state = (motion.root_p[f], motion.root_R[f], motion.root_v[f], motion.root_w[f], motion.q[f], motion.qd[f])
                actions = torch.zeros(2, 27)
                obs = mdp.obs(state, actions, torch.zeros(2, layout.dim), f)
                policy = Policy(mdp.obs_dim, motion.goal_dim(10), 27, enc_hidden=(32,), dec_hidden=(32,),
                                obs_err=mdp.obs_dim - 93)
                prediction = policy(obs[:, None].expand(-1, 10, -1), motion.goal(f, 10))
                self.assertEqual(prediction.shape, (2, 27))
                world = WorldModel(27, layout.dim, hidden=(32,), use_prev_action=True)
                next_state = world.step(state, prediction, actions, torch.zeros(2, layout.dim))
                reward = mdp.reward(next_state, f + 1, prediction, actions).sum()
                reward.backward()
                self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() for p in policy.parameters()))

    def test_existing_robot_fk(self):
        for name in ("g1mj", "rp1"):
            with self.subTest(robot=name):
                if name == "rp1" and not (Path(__file__).resolve().parents[1] / "data/rp1_28dof_mjlab/rp1_28dof.xml").is_file():
                    self.skipTest("RP1 regression needs its optional downloaded model")
                robot = get_robot(name)
                kin = Kinematics(robot, "cpu")
                model = mujoco.MjModel.from_xml_path(robot.mjcf_path)
                data = mujoco.MjData(model)
                data.qpos[:] = np.r_[[0., 0., 0.9, 1., 0., 0., 0.], robot.default_joint_pos_list()]
                mujoco.mj_forward(model, data)
                zero = torch.zeros(1, 3)
                p, r, _, _ = kin.forward(torch.tensor([[0., 0., 0.9]]), torch.eye(3)[None], zero, zero,
                                         torch.tensor([robot.default_joint_pos_list()]), torch.zeros(1, robot.num_joints))
                for i, body in enumerate(robot.tracked_bodies):
                    np.testing.assert_allclose(p[0, i], data.xpos[model.body(body).id], atol=2e-6)
                    np.testing.assert_allclose(r[0, i], data.xmat[model.body(body).id].reshape(3, 3), atol=2e-6)


if __name__ == "__main__":
    unittest.main()
