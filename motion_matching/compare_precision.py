"""Compare paired T3 MM datasets and optionally evaluate trusted policies at identical simulated states."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent


def stats(values):
    x = np.abs(np.asarray(values, dtype=np.float64)).ravel()
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite result")
    return dict(count=x.size, mean=float(x.mean()), rms=float(np.sqrt(np.mean(x*x))),
                p99=float(np.quantile(x, .99)), max=float(x.max()))


def pairs(a, b):
    def files(root):
        return {p.name: p for p in (root/"clips").glob("*.npz")}
    left, right = files(a), files(b)
    if not left or left.keys() != right.keys():
        raise ValueError("Expected matching, nonempty clips directories")
    return [(left[name], right[name]) for name in sorted(left)]


def policy_check(a, b, ckpt, out):
    # Run each snapshot in a fresh interpreter so its imports cannot leak into another policy.
    import mujoco as mj
    import torch
    from track_policy import PolicyStep
    from play import MJCF
    sys.path.insert(0, str(HERE.parent/"src/partymimic"))
    from mm_format import decode_future

    model = mj.MjModel.from_xml_path(str(MJCF))
    step = PolicyStep(ckpt, None, model, "motion_matching")
    diffs, actions = [], []

    def compare(pi, inputs, action):
        history, _ = inputs
        w = torch.from_numpy(mixed[t, :step.k+2])
        goal = step.policy.goal(w[:, 7:], w[:, :7])
        # Call forward directly to avoid recursing through the hook. Drive physics only with FP32.
        candidate = pi.forward(history, goal)
        diffs.append((candidate-action).numpy().reshape(-1))
        actions.append(action.numpy().reshape(-1))

    hook = step.policy.pi.register_forward_hook(compare)
    heights = []
    for left, right in pairs(a, b):
        with np.load(left) as raw, np.load(right) as half:
            pos = raw["body_pos_w"][:, 0]
            current = np.c_[pos, raw["body_quat_w"][:, 0], raw["joint_pos"]][:, None]
            full = np.concatenate((current, decode_future(raw, pos)), axis=1).astype(np.float64)
            mixed = np.concatenate((current, decode_future(half, pos)), axis=1)
        step.mm_step = lambda pad, reset=False: (full[t], None)
        for t in range(len(full)):
            pose, _ = step(None, reset=t == 0)
            heights.append(pose[2])
        print(ckpt.parent.name, left.name, len(diffs), flush=True)
    hook.remove()
    error = np.stack(diffs)
    report = dict(ckpt=str(ckpt), obs_err=step.obs_err, frames=len(error),
                  action_abs=stats(error), target_degrees=stats(np.rad2deg(error * step.scale)),
                  action_relative_rms=float(np.linalg.norm(error)/np.linalg.norm(actions)),
                  min_pelvis_height_m=float(min(heights)))
    out.write_text(json.dumps(report, indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fp32", type=Path)
    parser.add_argument("mixed", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, action="append", default=[])
    parser.add_argument("--policy-only", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.policy_only:
        policy_check(args.fp32, args.mixed, args.policy_only, args.out)
        return
    report = compare_data(args.fp32, args.mixed)
    report["policies"] = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ckpt in args.ckpt:
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp)/"policy.json"
            subprocess.run([sys.executable, __file__, args.fp32, args.mixed, "--policy-only", ckpt,
                            "--out", dst], check=True)
            report["policies"].append(json.loads(dst.read_text()))
    args.out.write_text(json.dumps(report, indent=2)+"\n")
    print(args.out)


def compare_data(a, b):
    import torch
    sys.path.insert(0, str(HERE.parent/"src"))
    from partymimic.kinematics import Kinematics
    from partymimic.motion import MotionLib
    from partymimic.robot import get_robot

    torch.set_num_threads(2)
    robot = get_robot("t3_27dof")
    kin = Kinematics(robot, "cpu")
    paths = pairs(a, b)
    for left, right in paths:
        with np.load(left) as x, np.load(right) as y:
            for key in ("fps", "joint_names", "body_pos_w", "body_quat_w", "joint_pos"):
                np.testing.assert_array_equal(x[key], y[key], err_msg=str(left))
            if (x["mm_version"].item(), y["mm_version"].item()) != (1, 2):
                raise ValueError("Expected fp32 v1 and mixed v2, in that order")
            # Certify that the only perturbation is the prescribed storage rounding.
            expected = x["mm_future"]
            expected[..., :3] -= x["body_pos_w"]
            np.testing.assert_array_equal(expected.astype(np.float16), y["mm_future"], err_msg=str(right))

    libs = [MotionLib.from_dir(str(root/"clips"), robot, kin, "cpu", "motion_matching") for root in (a, b)]
    f = torch.arange(libs[0].num_frames)
    full, half = [m.mm_window(f, 10).numpy() for m in libs]
    np.testing.assert_array_equal(full[:, 0], half[:, 0])
    ga, gb = [m.goal(f, 10).numpy().reshape(len(f), 10, 69) for m in libs]
    g = gb-ga
    delta = half[:, 1:]-full[:, 1:]
    norm = lambda x: np.linalg.norm(x, axis=-1)
    # Quaternion chord distance in double precision stays accurate for tiny rotations.
    q, r = (x[:, 1:, 3:7].astype(np.float64) for x in (full, half))
    q /= norm(q)[..., None]
    r /= norm(r)[..., None]
    angle = 4*np.arcsin(.5*np.minimum(norm(q-r), norm(q+r)))
    sizes = [sum(p.stat().st_size for p in group) for group in zip(*paths)]
    valid = np.ones(len(f), bool)
    valid[libs[0].clip_end.numpy()] = False
    t = np.flatnonzero(valid)

    def revisions(w):
        return 1000*norm(w[t, 10, :2] - w[t+1, 9, :2])

    original, decoded = revisions(full), revisions(half)
    changes = {}
    for threshold in (.1, 1.):
        old, new = original > threshold, decoded > threshold
        changes[str(threshold)] = dict(fp32=int(old.sum()), mixed=int(new.sum()),
                                       added=int((~old & new).sum()), missed=int((old & ~new).sum()))
    return dict(fp32_dir=str(a), mixed_dir=str(b), clips=len(paths), frames=len(f),
                predictions=int(len(f)*11), current_equal=True,
                policy_protocol="FP32 drives MuJoCo. Both predictions use the same observation history at each tick.",
                storage_rounding_verified=True, bytes_fp32=sizes[0], bytes_mixed=sizes[1],
                saved_percent=100*(1-sizes[1]/sizes[0]), revision_counts_by_threshold_mm=changes,
                root_xyz_mm=stats(norm(delta[..., :3])*1000),
                root_angle_deg=stats(np.rad2deg(angle)), joint_deg=stats(np.rad2deg(delta[..., 7:])),
                root_linear_mm_s=stats(norm(g[..., 9:12])*1000), root_angular_deg_s=stats(np.rad2deg(norm(g[..., 12:15]))),
                joint_deg_s=stats(np.rad2deg(g[..., 42:]*10)), goal_abs=stats(g),
                goal_relative_rms=float(np.linalg.norm(g)/np.linalg.norm(ga)))


if __name__ == "__main__":
    main()
