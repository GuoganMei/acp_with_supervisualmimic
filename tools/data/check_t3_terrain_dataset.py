"""Exercise the actual PartyMimic motion/terrain/goal/contact loaders, optionally the simulator.

This performs no optimization and does not load or train a policy.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from t3_h5_to_npz import atomic_json, sha256


@torch.no_grad()
def check(dataset: Path, device: str, simulate: bool) -> dict:
    os.environ["PM_LAZY_FK"] = "1"
    from partymimic import terrain
    from partymimic.dr import XiLayout
    from partymimic.kinematics import Kinematics
    from partymimic.mdp import MDP, flatten_state
    from partymimic.motion import MotionLib
    from partymimic.robot import get_robot

    terrain.enabled = True
    index = json.loads((dataset / "index.json").read_text())
    robot = get_robot("t3_27dof")
    assert index["joint_names"] == list(robot.joint_names)
    kin = Kinematics(robot, device)
    print("Loading all motion clips through MotionLib", flush=True)
    motion = MotionLib.from_dir(str(dataset / "clips"), robot, kin, device, index.get("motion_format", "ordinary"))
    count = motion.set_terrain(str(dataset / "clips"))
    assert len(motion.names) == index["num_clips"] and motion.num_frames == index["total_frames"]
    assert count == sum(r["source_dataset"] == "motionbricks_stairs" for r in index["clips"])
    for x in (motion.root_p, motion.root_R, motion.root_v, motion.root_w, motion.q, motion.qd, motion.terrain_boxes):
        assert torch.isfinite(x).all()
    rows = {Path(r["file"]).stem: r for r in index["clips"]}
    tj = json.loads((dataset / "clips/terrain.json").read_text())
    for i, name in enumerate(motion.names):
        boxes = np.asarray(tj[name]).reshape(-1, 7)
        np.testing.assert_allclose(motion.terrain_boxes[i, :len(boxes)].cpu(), boxes, atol=1e-6, rtol=1e-6)
    start, end = motion.clip_start, motion.clip_end
    fractions = torch.linspace(0, 1, 9, device=device)
    frames = (start[:, None] + ((end - start)[:, None] * fractions).long()).flatten()
    bp, bR, bv, bw = motion.bodies(frames)
    assert all(torch.isfinite(x).all() for x in (bp, bR, bv, bw))
    feet = [robot.tracked_bodies.index(s + "_ankle_roll_link") for s in ("left", "right")]
    foot_height = bp[:, feet, 2] - terrain.top(motion.terrain_boxes[motion.clip_id[frames]],
                                            bp[:, feet, 0], bp[:, feet, 1])
    interfaces = {}
    for interface in ("joint", "sparse5"):
        motion.set_interface(interface, robot.tracked_bodies)
        goal = motion.goal(frames, 10)
        assert torch.isfinite(goal).all()
        interfaces[interface] = list(goal.shape)
    motion.set_interface("joint", robot.tracked_bodies)
    print("Computing terrain-relative reference contact on every frame", flush=True)
    motion.set_ref_contact(feet)
    assert motion.ref_contact.shape == (motion.num_frames, 2) and torch.isfinite(motion.ref_contact).all()
    excess = torch.maximum(kin.q_lo - motion.q, motion.q - kin.q_hi).clamp(min=0)
    report = {"verified": True, "index_sha256": sha256(dataset / "index.json"),
              "checker_sha256": sha256(Path(__file__)),
              "torch": torch.__version__, "device": device,
              "motion_format": motion.motion_format, "mm_clips": motion.mm_clips,
              "clips": len(motion.names), "frames": motion.num_frames, "terrain_clips": count,
              "fk_sample_frames": len(frames), "goal_shapes": interfaces,
              "contact_frames": len(motion.ref_contact),
              "reference_contact_fraction": motion.ref_contact.mean(0).cpu().tolist(),
              "sample_ankle_height_above_terrain_range_m": [float(foot_height.min()), float(foot_height.max())],
              "frames_outside_joint_limits_1e-4": int((excess > 1e-4).any(-1).sum()),
              "max_joint_limit_excess_rad": float(excess.max()),
              "max_joint_speed_rad_s": float(motion.qd.abs().max()),
              "max_root_speed_m_s": float(motion.root_v.norm(dim=-1).max()),
              "limit_handling": "reported only; no source poses clamped or removed"}
    if simulate:
        from partymimic.env import TrackingSim, make_sim

        picked = []
        for category in sorted({r["category"] for r in index["clips"]}):
            ids = [i for i, n in enumerate(motion.names) if rows[n]["category"] == category]
            if category.startswith("stairs"):
                picked.append(next(i for i in ids if not rows[motion.names[i]]["mirrored"]))
                picked.append(next(i for i in ids if rows[motion.names[i]]["mirrored"]))
            else:
                picked.append(ids[0])
        assert len(set(picked)) == len(picked)
        layout = XiLayout(robot, device)
        q0 = torch.tensor(robot.default_joint_pos_list(), device=device)
        mdp = MDP(kin, motion, q0, layout.dim, robot.sensing)
        mdp.feet = feet
        print(f"Simulator check: {len(picked)} worlds, 10 control steps, no optimizer", flush=True)
        env = TrackingSim(make_sim(robot), len(picked), robot, motion, mdp, device,
                          eval_mode=True, reset_noise=False, randomize=False)
        clips = torch.tensor(picked, device=device)
        initial = (motion.clip_start[clips] + motion.clip_end[clips]) // 2
        env.reset(torch.arange(len(picked), device=device), initial)
        expected_boxes = motion.terrain_boxes[clips]
        torch.testing.assert_close(env.sim.model.geom_size[:, env.terrain_geom], expected_boxes[..., 3:6])
        torch.testing.assert_close(env.sim.data.mocap_pos[:, env.terrain_mocap], expected_boxes[..., :3])
        max_abs_state = 0.
        for _ in range(10):
            actions = (motion.q[env.f + 1] - q0) / env.alpha
            result = env.step(actions)
            state = flatten_state(env.state())
            assert torch.isfinite(state).all() and torch.isfinite(result["r"]).all()
            assert torch.isfinite(mdp.reward(env.state(), env.f, actions, actions, w_contact=.25)).all()
            max_abs_state = max(max_abs_state, float(state.abs().max()))
        report["simulator"] = {"worlds": len(picked), "control_steps": 10, "finite": True,
                               "terrain_geometry_matches": True, "max_abs_state": max_abs_state,
                               "clips": [motion.names[i] for i in picked],
                               "note": "reference PD smoke test, not learned-policy tracking evaluation"}
    atomic_json(dataset / "runtime_verification.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    print(json.dumps(check(args.dataset, args.device, args.simulate), indent=2), flush=True)


if __name__ == "__main__":
    main()
