"""Compare checkpoint tracking errors on an explicit NPZ library, in bounded batches.

Each full clip starts at its first reference frame. No noise, pushes, payload or
domain randomization. Error statistics use alive steps, including the terminating
step; completion means the full clip played without training termination. Tracking
success additionally requires every alive step to meet the reported thresholds.
Body errors align
reference XY and yaw to the robot, matching MDP.reward; global errors do not.
Checkpoints may use different reference interfaces.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault("PM_LAZY_FK", "1")

import torch

from partymimic.rotations import mm3, mv3, so3_log, yaw_mat


def pose_errors(p, R, q, bp, bR, rp, rR, rq, rbp, rbR, wrists, ankles):
    """Per-world errors; lengths in metres and angles in radians."""
    align = yaw_mat(mm3(R, rR.transpose(-1, -2)))
    anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
    target = anchor.unsqueeze(-2) + mv3(align.unsqueeze(-3), rbp - rp.unsqueeze(-2))
    distance = (target - bp).norm(dim=-1)
    return {
        "body_distance": distance.mean(-1),
        "body_squared": distance.square().mean(-1),
        "body_orientation_squared": so3_log(mm3(mm3(align.unsqueeze(-3), rbR).transpose(-1, -2), bR)).square().sum(-1).mean(-1),
        "global_body_distance": (rbp - bp).norm(dim=-1).mean(-1),
        "root_distance": (rp - p).norm(dim=-1),
        "joint_abs": (q - rq).abs().mean(-1),
        "wrist_distance": distance[:, wrists].mean(-1),
        "ankle_distance": distance[:, ankles].mean(-1),
    }


def error_metrics(sums, steps):
    """Convert accumulated metre/radian errors; no samples means no metric."""
    if not steps:
        return None
    total = lambda key: sums[key] / steps
    return {
        "body_mpjpe_mm": 1000 * total("body_distance"),
        "body_rmse_mm": 1000 * total("body_squared") ** 0.5,
        "body_orientation_rmse_deg": 180 / torch.pi * total("body_orientation_squared") ** 0.5,
        "global_body_mpjpe_mm": 1000 * total("global_body_distance"),
        "root_position_mean_mm": 1000 * total("root_distance"),
        "joint_mae_deg": 180 / torch.pi * total("joint_abs"),
        "wrist_mpjpe_mm": 1000 * total("wrist_distance"),
        "ankle_mpjpe_mm": 1000 * total("ankle_distance"),
    }


def tracking_pass(errors, args):
    """Per-step tracking gate, independent of the training fall detector."""
    return ((errors["body_distance"] <= args.max_body_error_mm / 1000)
            & (errors["joint_abs"] <= args.max_joint_error_deg * torch.pi / 180)
            & (errors["root_distance"] <= args.max_root_error_mm / 1000))


def summarize(rows):
    n = sum(r["steps"] for r in rows)
    if not n:
        return {"n_clips": len(rows), "steps": 0}
    sums = {key: sum(r["sums"][key] for r in rows) for key in rows[0]["sums"]}
    tail_steps = sum(r["tail_steps"] for r in rows)
    tail_sums = {key: sum(r["tail_sums"][key] for r in rows) for key in sums}
    return {
        "n_clips": len(rows), "steps": n,
        "completion_rate": sum(r["completed"] for r in rows) / len(rows),
        "tracking_success_rate": sum(r["tracking_success"] for r in rows) / len(rows),
        "mean_progress": sum(r["progress"] for r in rows) / len(rows),
        **error_metrics(sums, n),
        "tail_steps": tail_steps,
        "tail_metrics": error_metrics(tail_sums, tail_steps),
        "norm_return": sum(r["norm_return"] for r in rows) / len(rows),
    }


@torch.no_grad()
def evaluate(ckpt, files, args):
    import partymimic.networks as networks
    from partymimic.dr import XiLayout
    from partymimic.env import TrackingSim, make_sim
    from partymimic.kinematics import Kinematics
    from partymimic.mdp import MAX_STEP_REWARD, MDP
    from partymimic.motion import MotionLib, load_npz
    from partymimic.networks import Policy, policy_kwargs
    from partymimic.robot import get_robot

    torch.manual_seed(args.seed)
    dev = args.device
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    a = ck["args"]
    if a.get("terrain"):
        raise ValueError("This evaluator supports flat ground only")
    robot = get_robot(a["robot"])
    kin = Kinematics(robot, dev)
    wrists = [i for i, b in enumerate(robot.tracked_bodies) if "wrist" in b]
    ankles = [robot.tracked_bodies.index(side + "_ankle_roll_link") for side in ("left", "right")]
    K, H = a["goal_frames"], a["hist"]
    networks.AMP_DTYPE = torch.bfloat16 if a.get("amp") == "bf16" else None
    widths = lambda key: tuple(int(x) for x in a[key].split(","))
    rows, pi = [], None
    started = time.monotonic()
    for g0 in range(0, len(files), args.group):
        motion = MotionLib([str(p) for p in files[g0:g0 + args.group]], kin, dev, load_npz,
                           a.get("motion_format", "ordinary"), allow_ordinary_only=True)
        motion.set_interface(a.get("interface", "joint"), robot.tracked_bodies, a.get("obs_err") or "none")
        mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev),
                  XiLayout(robot, dev).dim, robot.sensing)
        if pi is None:
            pi = Policy(mdp.obs_dim, motion.goal_dim(K), robot.num_joints, hist=H,
                        enc_hidden=widths("enc_hidden"), dec_hidden=widths("dec_hidden"),
                        **policy_kwargs(a, robot)).to(dev)
            pi.load_state_dict(ck["pi"])
            pi.eval()
            del ck["pi"]
        C = len(motion.names)
        W = min(args.worlds, C)
        env = TrackingSim(make_sim(robot), W, robot, motion, mdp, dev, eval_mode=True, randomize=False)
        order = torch.argsort(motion.clip_len, descending=True)
        for c0 in range(0, C, W):
            clips = order[c0:c0 + W]
            n = len(clips)
            clip_of = torch.cat((clips, clips[torch.arange(W - n, device=dev) % n]))
            env.done_eval.zero_()
            env.failed_eval.zero_()
            env.reset(torch.arange(W, device=dev), motion.clip_start[clip_of].clone())
            ends = motion.clip_end[clip_of]
            lengths = motion.clip_len[clip_of] - 1
            count, ret = torch.zeros(W, device=dev), torch.zeros(W, device=dev)
            tail_count = torch.zeros(W, device=dev)
            within_thresholds = torch.ones(W, device=dev, dtype=torch.bool)
            acc, hist, step = None, None, 0
            while not bool(env.done_eval.all()):
                obs = env.observe()
                hist = obs[:, None].repeat(1, H, 1) if hist is None else torch.cat((hist[:, 1:], obs[:, None]), 1)
                action = pi(hist, motion.goal(env.f, K))
                alive = ~env.done_eval.clone()
                f1 = env.f + 1
                out = env.step(action)
                state = env.state()
                bp, bR, _, _ = kin.forward(*state)
                rbp, rbR, _, _ = motion.bodies(f1)
                errors = pose_errors(state[0], state[1], state[4], bp, bR,
                                     motion.root_p[f1], motion.root_R[f1], motion.q[f1], rbp, rbR, wrists, ankles)
                if acc is None:
                    acc = {k: torch.zeros(W, device=dev, dtype=torch.float64) for k in errors}
                    tail_acc = {k: torch.zeros_like(v) for k, v in acc.items()}
                    last_errors = {k: torch.zeros_like(v) for k, v in acc.items()}
                    peaks = {k: torch.zeros_like(acc[k]) for k in ("body_distance", "joint_abs", "root_distance")}
                    # Independent check that reported alignment matches the training reward.
                    torch.testing.assert_close(errors["body_squared"][alive], out["terms"]["e_body_pos"][alive],
                                               atol=1e-6, rtol=1e-4)
                if not bool(torch.stack([torch.isfinite(v[alive]).all() for v in errors.values()]).all()):
                    raise RuntimeError("Nonfinite active tracking metric")
                tail = alive & (f1 > ends - args.tail_frames)
                for k, values in errors.items():
                    acc[k] += torch.where(alive, values, 0.0).double()
                    tail_acc[k] += torch.where(tail, values, 0.0).double()
                    last_errors[k] = torch.where(alive, values.double(), last_errors[k])
                for k in peaks:
                    peaks[k] = torch.maximum(peaks[k], torch.where(alive, errors[k], 0.0))
                within_thresholds &= ~alive | tracking_pass(errors, args)
                tail_count += tail
                count += alive
                ret += torch.where(alive, out["r"], 0.0)
                env.f = torch.minimum(env.f, ends - 1)
                step += 1
                if step % 500 == 0:
                    print(f'{a["interface"]}: batch {c0 // W + 1}, step {step}, alive {int((~env.done_eval).sum())}, '
                          f'{time.monotonic() - started:.0f}s', flush=True)
            for i, clip in enumerate(clips.tolist()):
                sums = {k: v[i].item() for k, v in acc.items()}
                completed = not bool(env.failed_eval[i]) and count[i].item() == lengths[i].item()
                tail_sums = {k: v[i].item() for k, v in tail_acc.items()}
                row = {"name": motion.names[clip], "frames": int(lengths[i]) + 1,
                       "steps": int(count[i]), "failed": bool(env.failed_eval[i]),
                       "completed": completed, "tracking_success": completed and bool(within_thresholds[i]),
                       "progress": min(count[i].item() / lengths[i].item(), 1.0),
                       "norm_return": (ret[i] / (lengths[i] * MAX_STEP_REWARD)).item(), "sums": sums,
                       "tail_steps": int(tail_count[i]), "tail_sums": tail_sums,
                       "last_alive_metrics": error_metrics({k: v[i].item() for k, v in last_errors.items()}, 1),
                       "peak_body_mpjpe_mm": 1000 * peaks["body_distance"][i].item(),
                       "peak_joint_mae_deg": 180 / torch.pi * peaks["joint_abs"][i].item(),
                       "peak_root_position_mm": 1000 * peaks["root_distance"][i].item()}
                row["metrics"] = summarize([row])
                rows.append(row)
            print(f'{a["interface"]}: {len(rows)}/{len(files)} clips evaluated', flush=True)
        del env, mdp, motion
        gc.collect()
        if dev.startswith("cuda"):
            torch.cuda.empty_cache()
    return {"checkpoint": str(Path(ckpt).resolve()), "checkpoint_sha256": hashlib.sha256(Path(ckpt).read_bytes()).hexdigest(),
            "iteration": ck.get("iteration"), "interface": a["interface"], "robot": a["robot"],
            "eval_seconds": time.monotonic() - started, "all_alive_steps": summarize(rows),
            "completed_clips_only": summarize([r for r in rows if r["completed"]]), "per_clip": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ckpts", nargs="+")
    parser.add_argument("--motion_dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=128)
    parser.add_argument("--group", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max_clips", type=int, default=None, help="first N files, for a smoke run only")
    parser.add_argument("--tail_frames", type=int, default=10, help="report errors in the last N reference transitions")
    parser.add_argument("--max_body_error_mm", type=float, default=100., help="tracking success: per-step aligned body MPJPE limit")
    parser.add_argument("--max_joint_error_deg", type=float, default=10., help="tracking success: per-step joint MAE limit")
    parser.add_argument("--max_root_error_mm", type=float, default=300., help="tracking success: per-step global root distance limit")
    args = parser.parse_args()
    if args.worlds < 1 or args.group < 1:
        parser.error("--worlds and --group must be positive")
    if args.tail_frames < 1:
        parser.error("--tail_frames must be positive")
    if not all(0 < x < float("inf") for x in (args.max_body_error_mm, args.max_joint_error_deg, args.max_root_error_mm)):
        parser.error("tracking error limits must be positive and finite")
    files = sorted(args.motion_dir.glob("*.npz"))
    if args.max_clips is not None:
        files = files[:args.max_clips]
    if not files:
        parser.error("no NPZ clips")
    torch.backends.cuda.matmul.allow_tf32 = True
    result = {"motion_dir": str(args.motion_dir.resolve()), "seed": args.seed,
              "protocol": "full clips from first frame; no randomization or noise; deterministic policy; alive-step errors",
              "body_alignment": "reference XY and yaw aligned to robot, reference height retained",
              "completion_definition": "all reference transitions played without training termination",
              "tracking_success_definition": "completed and all alive steps meet all three error limits; configurable diagnostic, not a benchmark standard",
              "tracking_thresholds": {"body_mpjpe_mm": args.max_body_error_mm, "joint_mae_deg": args.max_joint_error_deg,
                                      "root_position_mm": args.max_root_error_mm},
              "tail_frames": args.tail_frames,
              "n_clips": len(files), "results": []}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for checkpoint in args.ckpts:
        r = evaluate(checkpoint, files, args)
        result["results"].append(r)
        temporary = args.out.with_suffix(args.out.suffix + ".tmp")
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        temporary.replace(args.out)
        print(json.dumps({k: v for k, v in r.items() if k != "per_clip"}), flush=True)


if __name__ == "__main__":
    main()
