"""Screen a frozen checkpoint on every terrain clip, without changing source data.

Training termination is reported separately from configurable tracking-error flags.
The original checkpoint's reference boundary handling is retained. Each motion
starts at frame zero, with no randomization, noise, resets, or pushes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault("PM_LAZY_FK", "1")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def write_results(out, metadata, rows, expected):
    terminated = [r for r in rows if r["terminated"]]
    tracking = [r for r in rows if r["tracking_flagged"]]
    failed = [r for r in rows if r["screen_failed"]]
    passed = [r for r in rows if not r["screen_failed"]]
    counts = {}
    for category in sorted({r["category"] for r in rows}):
        rr = [r for r in rows if r["category"] == category]
        counts[category] = {"evaluated": len(rr), "terminated": sum(r["terminated"] for r in rr),
                            "tracking_flagged": sum(r["tracking_flagged"] for r in rr),
                            "screen_failed": sum(r["screen_failed"] for r in rr)}
    summary = {**metadata, "complete": len(rows) == expected, "expected_clips": expected,
               "evaluated_clips": len(rows), "terminated": len(terminated),
               "tracking_flagged": len(tracking), "tracking_flagged_without_termination":
               sum(r["tracking_flagged"] and not r["terminated"] for r in rows),
               "screen_failed": len(failed), "screen_passed": len(passed), "by_category": counts}
    atomic_json(out / "summary.json", summary)
    for name, data in [("all", rows), ("terminated", terminated), ("tracking_flagged", tracking),
                       ("failed", failed), ("passed", passed)]:
        atomic_json(out / f"{name}.json", data)
        (out / f"{name}.txt").write_text("".join(r["file"] + "\n" for r in data))
    if rows:
        with (out / "all.csv").open("w", newline="") as stream:
            flat = [{**r, "reasons": ";".join(r["reasons"])} for r in rows]
            writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--worlds", type=int, default=512)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--joint-deg", type=float, default=10.)
    p.add_argument("--body-m", type=float, default=.30)
    p.add_argument("--sustain-s", type=float, default=.20)
    p.add_argument("--endpoint-joint-deg", type=float, default=20.)
    p.add_argument("--endpoint-body-m", type=float, default=.30)
    a = p.parse_args()
    if a.worlds < 1 or a.sustain_s <= 0:
        p.error("worlds and sustain-s must be positive")
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out / "summary.json").exists():
        p.error("output already contains a screening result; use a new directory")

    import torch
    import partymimic.networks as networks
    from partymimic import terrain
    from partymimic.dr import XiLayout
    from partymimic.env import TrackingSim, make_sim
    from partymimic.kinematics import Kinematics
    from partymimic.mdp import MAX_STEP_REWARD, MDP
    from partymimic.motion import CONTROL_DT, MotionLib, load_npz
    from partymimic.networks import Policy, policy_kwargs
    from partymimic.robot import get_robot
    from eval_tracking import pose_errors

    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = a.device
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    args = ck["args"]
    if not args.get("terrain"):
        raise ValueError("Checkpoint was not trained with terrain")
    terrain.enabled = True
    index = json.loads((a.dataset / "index.json").read_text())
    terrain_path = a.dataset / "clips/terrain.json"
    if sha256(terrain_path) != index["terrain_sha256"]:
        raise ValueError("Dataset terrain checksum differs from its index")
    boxes = json.loads(terrain_path.read_text())
    source = {Path(r["file"]).stem: r for r in index["clips"] if boxes[Path(r["file"]).stem]}
    files = [a.dataset / source[n]["file"] for n in sorted(source)]
    if not files:
        raise ValueError("No terrain clips")
    for f in files:
        if sha256(f) != source[f.stem]["sha256"]:
            raise ValueError(f"Motion checksum mismatch: {f}")
    metadata = {"checkpoint": str(a.checkpoint), "checkpoint_sha256": sha256(a.checkpoint),
                "checkpoint_iteration": int(a.checkpoint.stem.split("_")[-1]),
                "dataset": str(a.dataset), "index_sha256": sha256(a.dataset / "index.json"),
                "terrain_sha256": sha256(terrain_path), "evaluator_sha256": sha256(__file__),
                "protocol": "original checkpoint interface and endpoint handling; first-frame starts; no DR/noise; no auto-reset; alive post-step errors including terminal step",
                "filter_semantics": "screen_failed = simulator termination OR nonfinite OR tracking threshold flag; diagnostic thresholds are not source quality labels",
                "thresholds": {"sustained_joint_mae_deg": a.joint_deg, "sustained_global_body_mpjpe_m": a.body_m,
                               "continuous_duration_s": a.sustain_s, "endpoint_joint_mae_deg": a.endpoint_joint_deg,
                               "endpoint_global_body_mpjpe_m": a.endpoint_body_m},
                "seed": a.seed, "worlds": min(a.worlds, len(files)), "device": dev,
                "torch": torch.__version__, "gpu": torch.cuda.get_device_name(dev)}
    robot = get_robot(args["robot"])
    kin = Kinematics(robot, dev)
    motion = MotionLib([str(f) for f in files], kin, dev, load_npz,
                       args.get("motion_format", "ordinary"), allow_ordinary_only=True)
    motion.set_interface(args.get("interface", "joint"), robot.tracked_bodies, args.get("obs_err") or "none")
    assert motion.set_terrain(str(a.dataset / "clips")) == len(files)
    layout = XiLayout(robot, dev)
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), layout.dim, robot.sensing)
    K, H = args["goal_frames"], args["hist"]
    networks.AMP_DTYPE = torch.bfloat16 if args.get("amp") == "bf16" else None
    widths = lambda key: tuple(int(x) for x in args[key].split(","))
    pi = Policy(mdp.obs_dim, motion.goal_dim(K), robot.num_joints, hist=H,
                enc_hidden=widths("enc_hidden"), dec_hidden=widths("dec_hidden"), **policy_kwargs(args, robot)).to(dev)
    pi.load_state_dict(ck["pi"])
    pi.eval()
    del ck
    W = min(a.worlds, len(files))
    env = TrackingSim(make_sim(robot), W, robot, motion, mdp, dev, eval_mode=True, randomize=False)
    wrists = [i for i, n in enumerate(robot.tracked_bodies) if "wrist" in n]
    ankles = [robot.tracked_bodies.index(s + "_ankle_roll_link") for s in ("left", "right")]
    order = torch.argsort(motion.clip_len, descending=True)
    rows = []
    start = time.monotonic()
    write_results(a.out, metadata, rows, len(files))
    threshold_steps = math.ceil(a.sustain_s / CONTROL_DT - 1e-8)
    with torch.no_grad():
        for offset in range(0, len(files), W):
            clips = order[offset:offset + W]
            n = len(clips)
            clip_of = torch.cat((clips, clips[torch.arange(W - n, device=dev) % n]))
            env.done_eval.zero_()
            env.failed_eval.zero_()
            env.reset(torch.arange(W, device=dev), motion.clip_start[clip_of].clone())
            expected = motion.terrain_boxes[clip_of]
            torch.testing.assert_close(env.sim.model.geom_size[:, env.terrain_geom], expected[..., 3:6])
            torch.testing.assert_close(env.sim.data.mocap_pos[:, env.terrain_mocap], expected[..., :3])
            ends = motion.clip_end[clip_of]
            lens = motion.clip_len[clip_of] - 1
            count = torch.zeros(W, device=dev)
            valid_count, returns = count.clone(), count.clone()
            invalid = torch.zeros(W, device=dev, dtype=torch.bool)
            runs = torch.zeros(W, 2, device=dev, dtype=torch.long)
            max_runs = runs.clone()
            first_bad = torch.full((W, 2), -1, device=dev, dtype=torch.long)
            tail_sums = torch.zeros(W, 2, device=dev)
            tail_count = count.clone()
            acc, peak, last, hist, step = {}, {}, {}, None, 0
            while not bool(env.done_eval.all()):
                obs = env.observe()
                hist = obs[:, None].repeat(1, H, 1) if hist is None else torch.cat((hist[:, 1:], obs[:, None]), 1)
                action = pi(hist, motion.goal(env.f, K))
                alive = ~env.done_eval.clone()
                f1 = env.f + 1
                out = env.step(action)
                S = env.state()
                bp, bR, _, _ = kin.forward(*S)
                rbp, rbR, _, _ = motion.bodies(f1)
                err = pose_errors(S[0], S[1], S[4], bp, bR, motion.root_p[f1], motion.root_R[f1],
                                  motion.q[f1], rbp, rbR, wrists, ankles)
                err["joint_deg"] = err.pop("joint_abs") * (180 / math.pi)
                finite = torch.stack([torch.isfinite(x) for x in err.values()]).all(0)
                invalid |= alive & ~finite
                valid = alive & finite
                if not acc:
                    torch.testing.assert_close(err["body_squared"][valid], out["terms"]["e_body_pos"][valid],
                                               atol=1e-6, rtol=1e-4)
                    acc = {k: torch.zeros(W, device=dev, dtype=torch.float64) for k in err}
                    peak = {k: count.clone() for k in err}
                    last = {k: count.clone() for k in err}
                for k, x in err.items():
                    safe = torch.where(valid, x, 0.)
                    acc[k] += safe.double()
                    peak[k] = torch.maximum(peak[k], safe)
                    last[k] = torch.where(valid, x, last[k])
                bad = torch.stack((err["joint_deg"] > a.joint_deg, err["global_body_distance"] > a.body_m), -1)
                bad &= valid[:, None]
                runs = torch.where(alive[:, None], torch.where(bad, runs + 1, 0), runs)
                max_runs = torch.maximum(max_runs, runs)
                first_bad = torch.where((first_bad < 0) & (runs >= threshold_steps), step + 2 - runs, first_bad)
                is_tail = valid & (f1 > ends - K)
                tail_sums += torch.where(is_tail[:, None], torch.stack((err["joint_deg"], err["global_body_distance"]), -1), 0.)
                tail_count += is_tail
                count += alive
                valid_count += valid
                returns += torch.where(alive, torch.nan_to_num(out["r"]), 0.)
                env.f = torch.minimum(env.f, ends - 1)
                step += 1
                if step % 100 == 0:
                    print(f"batch {offset // W + 1}: step {step}, active {int((~env.done_eval).sum())}, elapsed {time.monotonic()-start:.1f}s", flush=True)
            for i, clip in enumerate(clips.tolist()):
                name = motion.names[clip]
                src = source[name]
                nvalid = max(float(valid_count[i]), 1.)
                terminated = bool(env.failed_eval[i]) or bool(invalid[i])
                completed = not terminated and int(count[i]) >= int(lens[i])
                reasons = []
                if terminated:
                    reasons.append("simulator_termination")
                if bool(invalid[i]):
                    reasons.append("nonfinite")
                if int(max_runs[i, 0]) >= threshold_steps:
                    reasons.append("sustained_joint_error")
                if int(max_runs[i, 1]) >= threshold_steps:
                    reasons.append("sustained_global_body_error")
                if completed and float(last["joint_deg"][i]) > a.endpoint_joint_deg:
                    reasons.append("endpoint_joint_error")
                if completed and float(last["global_body_distance"][i]) > a.endpoint_body_m:
                    reasons.append("endpoint_global_body_error")
                tracking = any(s not in ("simulator_termination", "nonfinite") for s in reasons)
                first = [int(x) for x in first_bad[i].tolist() if int(x) >= 0]
                tops = sorted({b[2] + b[5] for b in boxes[name]})
                row = {"name": name, "file": str(a.dataset / src["file"]), "source_motion": src["source_motion"],
                       "category": src["category"], "quality_status": src["quality_status"],
                       "mirrored": src["mirrored"], "terrain_mean_riser_m": tops[-1] / len(tops),
                       "terrain_total_height_m": tops[-1], "frames": int(motion.clip_len[clip]),
                       "steps": int(count[i]), "duration_s": int(lens[i]) * CONTROL_DT,
                       "progress": min(float(count[i] / lens[i]), 1.), "terminated": terminated,
                       "tracking_flagged": tracking, "screen_failed": terminated or tracking, "reasons": reasons,
                       "termination_s": float(count[i]) * CONTROL_DT if terminated else None,
                       "first_sustained_error_s": min(first) * CONTROL_DT if first else None,
                       "norm_return": float(returns[i] / (lens[i] * MAX_STEP_REWARD)),
                       "joint_mae_deg": float(acc["joint_deg"][i]) / nvalid,
                       "peak_joint_mae_deg": float(peak["joint_deg"][i]),
                       "end_joint_mae_deg": float(last["joint_deg"][i]),
                       "body_aligned_mpjpe_mm": float(acc["body_distance"][i]) / nvalid * 1000,
                       "global_body_mpjpe_mm": float(acc["global_body_distance"][i]) / nvalid * 1000,
                       "peak_global_body_mpjpe_mm": float(peak["global_body_distance"][i]) * 1000,
                       "end_global_body_mpjpe_mm": float(last["global_body_distance"][i]) * 1000,
                       "root_position_mean_mm": float(acc["root_distance"][i]) / nvalid * 1000,
                       "max_joint_error_run_s": int(max_runs[i, 0]) * CONTROL_DT,
                       "max_body_error_run_s": int(max_runs[i, 1]) * CONTROL_DT,
                       "tail_joint_mae_deg": float(tail_sums[i, 0] / tail_count[i]) if tail_count[i] else None,
                       "tail_global_body_mpjpe_mm": float(tail_sums[i, 1] / tail_count[i]) * 1000 if tail_count[i] else None}
                rows.append(row)
            metadata["eval_seconds"] = time.monotonic() - start
            summary = write_results(a.out, metadata, rows, len(files))
            print(json.dumps({k: summary[k] for k in ("evaluated_clips", "expected_clips", "terminated", "tracking_flagged", "screen_failed", "eval_seconds")}), flush=True)
    assert len(rows) == len(files) and len({r["name"] for r in rows}) == len(files)


if __name__ == "__main__":
    main()
