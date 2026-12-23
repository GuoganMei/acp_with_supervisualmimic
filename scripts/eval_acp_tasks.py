"""MuJoCo contact-only closed-loop qualification on fixed recordings and on fresh, motion-free scenes."""
import argparse
import contextlib
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from acp_play import Player
from partymimic.acp.hindsight import label_contacts
from partymimic.acp.labels import MIN_HOLD, WINDOW

KINDS = ("flat", "box", "stairs")
ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "configs/acp/eval_cases.json"


def frozen_planner(player, path):
    """ACP Fig. 7 ablation. Change only the test-time planner, never the actor or stored weights."""
    if path is None:
        return {}
    if player.stage != 3:
        raise ValueError("The frozen-planner comparison requires a Stage 3 tracker")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    config = ck["args"]
    progress = ck.get("acp_state", {})
    if not (config.get("acp") and config.get("acp_stage") == 2 and config.get("robot") == player.robot.name
            and progress.get("eta_obs") == progress.get("eta_rew") == 1. and progress.get("updates", 0) > 0):
        raise ValueError("Expected a Stage 2 planner with completed contact handover")
    player.planner.load_state_dict(ck["planner"], strict=True)
    player.planner.requires_grad_(False).eval()
    return dict(ablation="stage3_tracker_stage2_planner", planner_checkpoint=path.name,
                planner_iteration=ck["iteration"], planner_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def reference_contacts(player):
    """Privileged diagnostic. Keep the contact actor and change only the source of its nine plans."""
    from partymimic.acp.planner import reference_plan

    if player.free or player.stage not in (1, 2) or not player.v5:
        raise ValueError("The flat reference diagnostic requires a paired L or Stage 2 tracker")
    # L normally displays time-averaged upward force. Report the same peak net
    # support as Stage 2 here. Neither controller takes that measurement as input.
    player.peak_support = True
    if player.planner is not None:
        def get_plan(features):
            return reference_plan(player.state(), *player.labels.targets([player.f]))
        player.planner = SimpleNamespace(plan=get_plan)
    return dict(ablation="privileged_flat_reference_contacts", force_sensor="peak_net")


def stick_response(p):
    """Drive a constant body-frame command and release it. Report measurements without a pass cutoff."""
    tests = ((.85, 0., 0.), (.55, .28, 0.), (.55, -.28, 0.), (.60, 0., .5),
             (.60, 0., -.5), (0., .3, 0.), (0., -.3, 0.), (-.4, 0., 0.))
    rows = []
    for command in tests:
        p.reset(0)
        pose = [p.data.qpos[:7].copy()]
        for tick in range(500):
            ramp = np.clip((tick-25)/20, 0., 1.) * np.clip((390-tick)/25, 0., 1.)
            p.step(np.asarray(command) * ramp)
            pose.append(p.data.qpos[:7].copy())
            if p.data.qpos[2] < .45:
                break
        x, y, _, qw, qx, qy, qz = np.asarray(pose).T
        yaw = np.unwrap(np.arctan2(2*(qw*qz + qx*qy), 1-2*(qy*qy + qz*qz)))
        c, s = np.cos(yaw[:-1]), np.sin(yaw[:-1])
        dx, dy = np.diff(x), np.diff(y)
        v = 50*np.stack((dx*c+dy*s, dy*c-dx*s, np.diff(yaw)), -1)
        rows.append(dict(cmd=command, ticks=len(v),
                         response=v[110:360].mean(0).tolist() if len(v) >= 360 else None,
                         release=v[440:].mean(0).tolist() if len(v) == 500 else None))
    return rows


def cases(p, quick=False, *, sweep=False):
    if getattr(p, "course", False):
        speeds = [x/100 for x in range(50, 111, 5)] if sweep else [.70, .85, .95]
        for speed in ([.70] if quick else speeds):
            yield "stairs_15", 0, 1350, speed
        return
    if p.free:
        for speed in ([.85] if quick else [.4, .65, .85, 1.1, 1.4]):
            yield "flat", 0, 500, speed
        for speed in ([.7] if quick else [.35, .55, .7, .9, 1.1]):
            yield "box58", 0, 750, speed
        for cm in ([15] if quick else [10, 12, 14, 15, 16, 18, 20]):
            yield f"stairs_{cm}", 0, 750, .62
        return
    fixed = json.loads(FIXTURES.read_text())
    limit = 1 if quick else None
    for name, start, length in fixed["flat"][:limit]:
        yield name, start, length, None
    for group in ("box", "stairs"):
        for name in fixed[group][:limit]:
            yield name, 0, None, None


def contact_metrics(pose, centers, loads, plans):
    """Compare predictions with future measured onsets. Ignore the right-censored final window."""
    stop = len(plans) - (WINDOW + MIN_HOLD - 1)
    if stop < 2:
        return {}
    data = [torch.tensor(np.asarray(x), dtype=torch.float32) for x in (pose, centers, loads, plans)]
    origin, xyz, load, predicted = data
    target, valid = label_contacts(origin[None], xyz[None], load[None], torch.tensor([len(plans)]),
                                    torch.zeros(1, 9, dtype=torch.bool))
    error = (target[0] - predicted).norm(dim=-1)
    occupancy = predicted.ne(0).any(-1)
    result = {}
    for name, sl in (("feet", slice(0, 2)), ("knees", slice(2, 4)), ("hands", slice(4, 6))):
        a, b = valid[0, 1:stop, sl], occupancy[1:stop, sl]
        matched = a & b
        result[name] = {"truth": int(a.sum()), "predicted": int(b.sum()), "matched": int(matched.sum()),
                        "sum_error_m": float(error[1:stop, sl][matched].sum())}
    return result


def score(p, length, *, gait=False):
    """Full approach from the specified start. No mid-rollout resets or termination retries."""
    shift = p.f
    frames = min(length or (len(p.pose)-1), len(p.pose)-1-shift)
    poses, commands, contacts, palms, plans = [], [], [], [], []
    centers, local, origins = [], [], []
    for _ in range(frames):
        if p.planner is not None:
            x, y, z, qw, qx, qy, qz = p.data.qpos[:7]
            yaw = np.arctan2(2*(qw*qz+qx*qy), 1-2*(qy*qy+qz*qz))
            origins.append((x, y, z, np.cos(yaw), np.sin(yaw)))
        if not p.step():
            raise RuntimeError("Unexpected end of scene")
        if p.planner is not None:
            local.append(p.plan_local.copy())
        if p.planner is not None or gait:
            centers.append(p.actual.copy())
        poses.append(p.data.qpos.copy())
        commands.append(p.command.copy())
        contacts.append(p.load_n.copy())
        palms.append(bool(((p.load_n[4:6] > 1) & (p.actual[4:6, 2] > .50)).any()))
        plans.append(len(p.predicted))
        if p.data.qpos[2] < .28:
            break
    q = np.asarray(poses)
    if not np.isfinite(q).all():
        raise ValueError("Simulation diverged")
    end = q[-1, :3]
    tilt = 1 - 2*(q[:, 4:6]**2).sum(-1)
    initial = p.pose[shift]
    dx = np.diff(q[:, :2], axis=0, prepend=initial[None, :2])
    quat = np.vstack((initial[3:7], q[:-1, 3:7]))
    w, x, y, z = quat.T
    angle = np.arctan2(2*(w*z+x*y), 1-2*(y**2+z**2))
    speed = (dx[:, 0] * np.cos(angle) + dx[:, 1] * np.sin(angle)) * 50
    cmd = np.asarray(commands)[:, 0]
    alive = bool(len(q) == frames and (tilt > -.42).all() and (tilt[-20:] > .75).all())
    result = dict(clip=p.name, start=shift, ticks=len(q), end=end.round(4).tolist(), alive=alive,
                  max_z=float(q[:, 2].max()), min_z=float(q[:, 2].min()), final_upright=float(tilt[-1]),
                  palm_ticks=sum(palms), planned_bodies=float(np.mean(plans)) if p.stage > 1 else None,
                  speed=float(speed.mean()), vx=float(cmd.mean()), stick_speed=p.speed)
    if p.box == 0:
        err = abs(speed.mean()-cmd.mean())
        active = np.asarray(contacts)[:, :2] > 1
        transitions = (active[1:] & ~active[:-1]).sum(0)
        landed = np.where(active[1:] & ~active[:-1])[1]
        # Count changes of support side separately from brief force flicker.
        alternating = int(np.count_nonzero(np.diff(landed)))
        result.update(speed_error=float(err), foot_onsets=transitions.tolist(),
                      alternating=alternating, double_support=float(active.all(-1).mean()))
        if p.free:
            # A large circle can have a perfect body-frame vx. Require actual travel down the lane.
            lateral = abs(q[:, 1]).max()
            heading = abs(angle[-20:]).mean()
            result.update(lateral=float(lateral), heading_error=float(heading))
            straight = lateral < max(.4, .15 * end[0]) and heading < .4 and end[0] > 2.
        else:
            expected = p.pose[shift+1:shift+1+len(q)]
            straight = np.linalg.norm(end[:2] - expected[-1,:2]) < max(.50, .2*np.linalg.norm(
                expected[0,:2]-expected[-1,:2]))
        passed = (alive and straight and (q[:, 2] > .58).all() and err < max(.25, .35 * abs(cmd.mean()))
                  and (transitions > 0).all() and alternating >= 3)
    elif p.box == 1:
        b = np.array(p.mapping[p.name][0])
        axis = np.array([-np.sin(b[6]), np.cos(b[6])])
        delta = q[:, :2]-b[:2]
        axis *= -np.sign(delta[0] @ axis)
        travel = delta @ axis
        over = np.abs(travel) < b[4]
        sideways = delta @ np.array([-axis[1], axis[0]])
        near = (travel >= -b[4]-.40) & (travel <= -b[4]) & (abs(sideways) < b[3])
        above = over & (abs(sideways) < b[3]) & (q[:, 2] > 1.15)
        past = (travel > b[4]+.20) & (q[:, 2] > .62) & (q[:, 2] < 1.)
        passed = (alive and travel[0] < -b[4] and above.any() and abs(sideways[over]).max() < b[3]
                  and past[-20:].all())
        result.update(clearance=float(travel[-1]-b[4]), approached=bool(near.any()),
                      over_box=bool(above.any()), landed=bool((past & above.cumsum().astype(bool)).any()),
                      palm_first=int(np.argmax(palms))+1 if any(palms) else None)
    else:
        last = np.asarray(p.mapping[p.name][-1])
        ztop = last[2]+last[5]
        on_top = ((np.abs(q[:, :2]-last[:2]) < last[3:5]).all(1) &
                  (np.abs(q[:, 2] - ztop - .83) < .18) & (tilt > .72))
        result.update(height=float(ztop), top_ticks=int(on_top.sum()))
        passed = alive and on_top[-20:].all() and q[0, 2] < 1.
        if p.combined:
            b = p.mapping["box58"][0]  # fixed long axis parallel to world y
            over = abs(q[:, 0] - b[0]) < b[4]
            across = over & (abs(q[:, 1] - b[1]) < b[3]) & (q[:, 2] > 1.15)
            first = p.mapping[p.name][0]
            between = ((q[:, 0] > b[0]+b[4]+.20) & (q[:, 0] < first[0]-first[3])
                       & (q[:, 2] > .62) & (q[:, 2] < 1.) & (tilt > .72) & (across.cumsum() > 0))
            landed = len(q) >= 20 and np.convolve(between, np.ones(20), "valid").max() >= 20
            crossed = across.any() and (abs(q[over, 1] - b[1]) < b[3]).all()
            result.update(over_box=bool(crossed), landed=bool(landed))
            passed = passed and crossed and landed
    if not p.free:
        expected = p.pose[shift+1:shift+1+len(q)]
        result["joint_rmse"] = float(np.sqrt(np.mean((expected[:, 7:]-q[:, 7:])**2)))
        result["xy_error_m"] = float(np.linalg.norm(expected[:, :2]-q[:, :2], axis=1).mean())
    if gait and p.box == 0:
        if __package__:
            from .acp_gait import flat_gait
        else:
            from acp_gait import flat_gait
        result["gait"] = flat_gait(p, q, centers, contacts, None if p.free else expected)
    if p.planner is not None:
        result["next_contact"] = contact_metrics(origins, centers, contacts, local)
    result["passed"] = bool(passed)
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ckpt", type=Path)
    parser.add_argument("--clips", type=Path, default=Path("tmp/acp/clips"))
    parser.add_argument("--suite", choices=("free", "paired", "both", "course", "sweep", "stick", "gait", "reference-flat"),
                        default="both", help="sweep tests 0.50 to 1.10 m/s. reference-flat uses privileged labels")
    parser.add_argument("--with-gait", action="store_true", help="Also measure stance slip and flat gait")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--stage2-planner", type=Path, help="Ablation only, replace the Stage 3 contact planner")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    diagnostic = args.suite == "reference-flat"
    if diagnostic and args.stage2_planner:
        parser.error("Choose a single planner ablation")
    torch.set_num_threads(1)
    if torch.load(args.ckpt, map_location="meta", weights_only=True)["args"].get("acp_command") == "goal_xy":
        parser.error("Velocity benchmarks require a velocity checkpoint. Use eval_acp_goals.py for XY.")
    results = defaultdict(list)
    output = args.output
    output.parent.mkdir(exist_ok=True, parents=True)
    if args.suite == "stick":
        p = Player(SimpleNamespace(ckpt=args.ckpt, clips=None, terrain="flat", start_frame=0,
                                   clip=None, acp_free=True, acp_encoder="contact"))
        comparison = frozen_planner(p, args.stage2_planner)
        report = dict(checkpoint=args.ckpt.name, sha256=hashlib.sha256(args.ckpt.read_bytes()).hexdigest(),
                      stage=p.stage, iteration=p.iteration, axes=["vx_m_s", "vy_m_s", "wz_rad_s"],
                      response_seconds=[2.2, 7.2], release_seconds=[8.8, 10.], trials=stick_response(p), **comparison)
        output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        return
    course = args.suite in ("course", "sweep")
    for free in ((True,) if course else (True, False)):
        if args.suite == ("paired" if free else "free") or (diagnostic and free):
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            p = Player(SimpleNamespace(ckpt=args.ckpt, clips=args.clips, terrain="course" if course else "flat", start_frame=0,
                                       clip=None, acp_free=free, acp_encoder="contact"))
        comparison = reference_contacts(p) if diagnostic else frozen_planner(p, args.stage2_planner)
        for name, start, length, speed in cases(p, args.quick, sweep=args.suite == "sweep"):
            if (diagnostic or args.suite == "gait") and p.mapping[name]:
                continue
            p.box = min(2, len(p.mapping[name]))
            p.index = p.clips[p.box].index(name)
            p.speed = speed
            with contextlib.redirect_stdout(io.StringIO()):
                p.load(start)
            row = score(p, length, gait=args.with_gait or diagnostic or args.suite == "gait")
            key = "course" if course else ("free_" if free else "paired_") + KINDS[p.box]
            results[key].append(row)
            print(key, row["clip"], speed, row["passed"], row["end"], flush=True)
    summary = {k: [sum(r["passed"] for r in v), len(v)] for k, v in results.items()}
    path = args.ckpt.resolve()
    report = dict(ckpt=str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
                  sha256=hashlib.sha256(path.read_bytes()).hexdigest(), stage=p.stage, iteration=p.iteration,
                  fixtures_sha256=hashlib.sha256(FIXTURES.read_bytes()).hexdigest() if
                  args.suite in ("paired", "both", "gait", "reference-flat") else None,
                  quick=args.quick, summary=summary, trials=results, **comparison)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
