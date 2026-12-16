"""Track live MM poses with a T3 joint-interface PartyMimic checkpoint."""
from collections import deque
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
import torch


def heading_error(rot, delta):
    """Reference minus simulated pelvis, in the simulated robot's yaw frame (meters)."""
    x, y = rot[0], rot[3]
    dx, dy = delta
    return np.array([x*dx+y*dy, x*dy-y*dx]) / np.sqrt(x*x+y*y+1e-9)


class PolicyStep:
    def __init__(self, ckpt, mm_step, visual_model, motion_format=None):
        # Prefer the exact training snapshot bundled alongside the downloaded checkpoint.
        root = Path(ckpt).resolve().parent / "source"
        if not (root / "src/partymimic").is_dir():
            root = Path(__file__).resolve().parents[1]
        sys.path[:0] = [str(root/"src"), str(root/"tools")]
        import export_deploy_onnx as deploy
        from mjlab.scene import Scene
        from partymimic.env import make_scene_cfg, make_sim, DECIMATION, CONTROL_DT

        torch.set_num_threads(2)
        pi, args = deploy.load(str(ckpt))
        robot = deploy.SPEC
        self.obs_err = args.get("obs_err", "none")
        if (robot.name, args["interface"]) != ("t3_27dof", "joint") or self.obs_err not in ("none", "xy"):
            raise ValueError("Expected t3_27dof, joint, obs_err=none or xy")
        def build(boxes):
            scene = Scene(make_scene_cfg(robot, 1), "cpu")
            for i, (pos, size) in enumerate(boxes):
                scene.spec.worldbody.add_geom(name=f"step_{i}", type=mj.mjtGeom.mjGEOM_BOX,
                                              pos=pos, size=size)
            model = scene.compile()
            make_sim(robot).mujoco.apply(model)
            return model

        self.build_model = build
        self.boxes = None
        self.set_terrain(())
        self.substeps = DECIMATION
        self.dt = CONTROL_DT
        for model in (visual_model, self.model):
            names = [model.joint(i).name.split("/")[-1] for i in range(1, model.njnt)]
            if names != list(robot.joint_names):
                raise ValueError("Joint order does not match checkpoint")
        if not np.array_equal(self.model.actuator_trnid[:, 0], np.arange(1, 28)):
            raise ValueError("Actuator order does not match joint order")
        self.q0 = np.array(robot.default_joint_pos_list())
        self.scale = np.array(robot.action_scale_list())
        self.h = args["hist"]
        self.k = args["goal_frames"]
        motion_format = motion_format or args.get("motion_format", "ordinary")
        self.use_preview = motion_format == "motion_matching"
        if self.use_preview and not 1 <= self.k <= 10:
            raise ValueError("motion_matching requires 1..10 goal frames")
        self.policy = deploy.DeployBlink(pi, self.h, self.k, 27).eval()
        self.mm_step = mm_step
        self.window = deque(maxlen=self.k+2)
        self.target_xy = None
        self.history = deque(maxlen=self.h)
        self.action = np.zeros(27)
        print(f"Loaded {ckpt} | obs_err={self.obs_err} | {self.h} history, {self.k} goals, "
              f"{motion_format}, {0 if self.use_preview else (self.k+1)*self.dt:.2f}s reference delay", flush=True)

    def set_terrain(self, boxes):
        if boxes != self.boxes:
            self.model = self.build_model(boxes)
            self.data = mj.MjData(self.model)
            self.boxes = boxes
            if hasattr(self, "window"):
                self.window.clear()

    @torch.inference_mode()
    def __call__(self, pad, reset=False):
        d = self.data
        starting = reset or not self.window
        if starting:
            mj.mj_resetData(self.model, d)
            self.window.clear()
            self.history.clear()
            self.action.fill(0)
        if self.use_preview:
            # One live tick issues all goals, replacing every prediction from the last tick.
            poses, ctl = self.mm_step(pad, reset=starting)
            self.window.clear()
            self.window.extend(poses[:self.k+2])
        else:
            if starting:
                for i in range(self.k+1):
                    self.window.append(self.mm_step((0.,)*7, reset=i == 0)[0])
            ref, ctl = self.mm_step(pad)
            self.window.append(ref)
        if starting:
            d.qpos[:] = self.window[0]
            mj.mj_differentiatePos(self.model, d.qvel, self.dt, self.window[0], self.window[1])
        rot = np.empty(9)
        mj.mju_quat2Mat(rot, d.qpos[3:7])
        proprio = np.concatenate((d.qpos[7:]-self.q0, d.qvel[6:], d.qvel[3:6], -rot[6:], self.action))
        quat = np.concatenate((d.qpos[3:7], self.window[0][3:7]))
        entry = (proprio, quat)
        if self.obs_err == "xy":
            entry += (heading_error(rot, self.window[0][:2] - d.qpos[:2]),)
        self.history.append(entry)
        while len(self.history) < self.h:
            self.history.append(self.history[-1])
        obs, orient, *extra = (torch.from_numpy(np.stack(x).astype(np.float32)) for x in zip(*self.history))
        window = torch.from_numpy(np.stack(self.window).astype(np.float32))
        history = self.policy.obs(obs, orient)
        if self.obs_err == "xy":
            history = torch.cat((history, extra[0].unsqueeze(0)), dim=-1)
        goal = self.policy.goal(window[:, 7:], window[:, :7])
        self.action = self.policy.pi(history, goal).reshape(27).numpy()
        if not np.isfinite(self.action).all():
            raise RuntimeError("Non-finite policy action")
        d.ctrl[:] = self.q0 + self.scale * self.action
        # At f, only the current MM point is final. Display it with the pre-step robot.
        if self.use_preview:
            self.target_xy = self.window[0][:2].copy()
            pose = d.qpos.copy()
        mj.mj_step(self.model, d, nstep=self.substeps)
        if self.use_preview:
            return pose, ctl
        # The displayed state is now f+1. Pair it with f+1, not the newest
        # lookahead sample (f+K+1) or the pre-step observation (f).
        self.target_xy = self.window[1][:2].copy()
        return d.qpos.copy(), ctl
