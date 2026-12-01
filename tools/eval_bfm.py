"""Run PartyMimic deployment ONNX policies through the local tars_bfm evaluators.

Only the observation/session interface is adapted. BFM owns motion loading,
physics, PD control, resets, failure checks, metrics and summary aggregation.
"""
from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import mujoco
import numpy as np
import onnxruntime as ort


class InputPack(dict):
    # The BFM loop adds a batch axis to its single-input observation.
    def __getitem__(self, key):
        return self if key is None else super().__getitem__(key)


class PartySession:
    def __init__(self, session):
        self.session = session

    def run(self, names, inputs):
        action = self.session.run(["action"], inputs["policy"])[0]
        if not np.isfinite(action).all():
            raise FloatingPointError("non-finite policy output")
        return [action.reshape(1, -1)]


class PartyObsBuilder:
    def __init__(self, cfg, **_):
        self.cfg = cfg
        self.proprio = deque(maxlen=cfg.hist)
        self.quats = deque(maxlen=cfg.hist)
        self.prev = np.zeros(len(cfg.joint_names), np.float32)
        self.q0 = np.asarray(cfg.default_joint_pos, np.float32)
        if cfg.interface == "sparse5":
            self.fk = mujoco.MjData(cfg.env.model)
            self.kp_ids = [cfg.env.model.body(n).id for n in (
                "pelvis", "waist_yaw_link", "left_wrist_roll_link",
                "right_wrist_roll_link", "left_ankle_roll_link", "right_ankle_roll_link",
            )]

    def push(self, ang_vel, gravity, joint_pos, joint_vel):
        prop = np.concatenate((joint_pos - self.q0, joint_vel, ang_vel, gravity, self.prev)).astype(np.float32)
        if not self.proprio:
            self.proprio.extend([prop.copy() for _ in range(self.cfg.hist)])
        else:
            self.proprio.append(prop)

    def push_action(self, action):
        self.prev = action.copy()

    def build(self, *, root_quat_xyzw, ref_root_pos, ref_root_quat, ref_joint_pos):
        sim_q = root_quat_xyzw[[3, 0, 1, 2]]
        ref_q = ref_root_quat[:, [3, 0, 1, 2]]
        pair = np.concatenate((sim_q, ref_q[0])).astype(np.float32)
        if not self.quats:
            self.quats.extend([pair.copy() for _ in range(self.cfg.hist)])
        else:
            self.quats.append(pair)
        pack = InputPack(proprio=np.asarray(self.proprio, np.float32).reshape(-1),
                         root_quat_hist=np.asarray(self.quats, np.float32).reshape(-1))
        if self.cfg.interface == "joint":
            pack["ref_joint_pos"] = ref_joint_pos.astype(np.float32).reshape(-1)
            pack["ref_root"] = np.concatenate((ref_root_pos, ref_q), axis=-1).astype(np.float32).reshape(-1)
        else:
            # The joint policy receives these same reference joints/root. Supply
            # their six FK poses to sparse5, using BFM's reference robot model.
            poses = []
            for p, q, j in zip(ref_root_pos[:self.cfg.goal_frames + 1],
                               ref_q, ref_joint_pos):
                self.fk.qpos[:3] = p
                self.fk.qpos[3:7] = q
                self.fk.qpos[7:] = j[self.cfg.env.sim_to_policy]
                mujoco.mj_kinematics(self.cfg.env.model, self.fk)
                poses.append(np.concatenate((self.fk.xpos[self.kp_ids], self.fk.xquat[self.kp_ids]), axis=-1))
            pack["ref_kp"] = np.asarray(poses, np.float32).reshape(-1)
        return pack


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bfm", type=Path, default=Path("/home/tars/wbc/tars_bfm"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--interface", choices=("joint", "sparse5"), required=True)
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--motion-index", type=int, default=-1)
    parser.add_argument("--duration", type=float, default=120.)
    parser.add_argument("--video", action="store_true", help="Use BFM sim2sim.py full-sequence video/trajectory workflow")
    args = parser.parse_args()
    root = args.run.resolve()
    sys.path.insert(0, str(args.bfm.resolve() / "mujoco_evaluation"))
    import sim2sim_heft as heft

    cfg = SimpleNamespace(**json.loads((root / "config.json").read_text()))
    cfg.interface = args.interface
    cfg.onnx_path = str(root / "exports" / f"{args.interface}.onnx")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    original_constructor = ort.InferenceSession
    session = original_constructor(cfg.onnx_path, sess_options=options, providers=["CPUExecutionProvider"])
    check = np.load(root / "exports" / f"{args.interface}.check.npz")
    prediction = session.run(["action"], {x.name: check[x.name] for x in session.get_inputs()})[0]
    export_error = float(np.max(np.abs(prediction - check["action"])))
    if export_error > 1e-4:
        raise AssertionError(f"ORT vs Torch export error: {export_error}")
    print(f"ORT export check max error: {export_error:.9g}", flush=True)
    wrapped = PartySession(session)

    if args.video:
        import sim2sim as visual
        visual.ObsBuilder = PartyObsBuilder
        env = visual.MuJoCoEnv(str(root / "assets/robot.xml"), cfg)
        cfg.env = env
        motion = visual.MotionLoader(str(args.motion.resolve()), env.dof_names)
        env.set_state(motion.root_pos[0], visual.quat_xyzw_to_wxyz(motion.root_quat[0]), motion.joint_pos[0])
        recorder = visual.Recorder(env.model, str(root / "videos" / args.tag), fps=50., width=640, height=480)
        # Keep BFM's complete sim2sim loop and record, including behaviour after
        # a fall. A second metrics run supplies the standardized fall timestamp.
        visual._run_policy(env, motion, None, wrapped, cfg,
                           visual.build_default_joint_pos(cfg, env.dof_names),
                           visual.build_action_scaling(cfg, env.dof_names),
                           *visual.build_pd_gains(cfg, env.dof_names),
                           recorder=recorder, ghost=True)
        print(f"VIDEO_DIR={recorder.out_dir}", flush=True)
    else:
        heft.ObsBuilder = PartyObsBuilder
        env = heft.MuJoCoEnv(str(root / "assets/robot.xml"), cfg)
        cfg.env = env
        # run_metrics constructs its session internally. Reuse the verified
        # multi-input session while leaving the rest of that function intact.
        ort.InferenceSession = lambda *a, **kw: wrapped
        try:
            heft.run_metrics(SimpleNamespace(
                motion=str(args.motion.resolve()), pkg=str(root / "exports" / args.interface),
                output_dir=str(root / "metrics"), run_tag=args.tag, no_timestamp=True,
                motion_body_order=None, motion_index=args.motion_index,
                metric_keypoint_bodies=None, record_video=False,
                simulation_duration=args.duration, min_root_height=0.5,
                target_z_zero=False, quiet=True,
            ), cfg, env)
        finally:
            ort.InferenceSession = original_constructor


if __name__ == "__main__":
    main()
