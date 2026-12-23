"""Fixed MuJoCo Play panel for comparing ACP checkpoints independently of training rewards."""
import argparse
import contextlib
import csv
import io
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from acp_play import Player
from partymimic.mdp import RewardCfg
from partymimic.motion import CONTROL_DT
from partymimic.rotations import quat_to_mat


def panel(player):
    groups = defaultdict(list)
    for name in player.clips[1]:
        with np.load(player.root / (name + ".npz")) as data:
            speed = round(float(data["velocity_command"][:, 0].max()), 2)
        groups[name.split("_")[2], speed].append(name)
    assert len(groups) == 16 and min(map(len, groups.values())) >= 2
    for names in groups.values():
        for name in (names[0], names[-1]):
            yield 1, name
    for name in player.clips[0][::40]:
        yield 0, name


def evaluate(player, full, frames=None):
    p = player
    if frames is None:
        start = 0 if full or not p.box else max(0, p.first - 100)
        stop = (min(len(p.pose)-33, int(p.labels.spans[0,1])+50)
                if p.box else min(len(p.pose)-1, 500))
    else:
        start, stop = frames
    p.reset(start)
    poses, contacts, centers = [], [], []
    while p.f < stop:
        if not p.step():
            raise RuntimeError(p.name)
        poses.append(p.data.qpos.copy())
        contacts.append(p.load_n > 1.)
        centers.append(p.actual.copy())
    x = np.asarray(poses)
    if not np.isfinite(x).all():
        raise ValueError(p.name)
    window = slice(start+1, stop+1)
    ref = p.pose[window]
    cfg = RewardCfg()
    tilt = 1-2*(x[:,4]**2+x[:,5]**2)
    failed = ((np.abs(x[:,2]-ref[:,2]) > cfg.term_height) |
              (np.abs(tilt-p.motion.root_R[window,2,2].numpy()) > cfg.term_tilt)).any()
    # Identical Play metric in both arms: mean upward force over the tick.
    ids = slice(4,6) if p.box else slice(0,2)
    real = np.asarray(contacts)[:,ids]
    active = p.labels.active[window,ids].numpy()
    paired = real & active
    gap = np.linalg.norm(np.asarray(centers)[:,ids] - p.labels.xyz[window,ids].numpy(), axis=-1)
    # Independently score all nine link origins even on frames without support.
    state = torch.tensor(x, dtype=torch.float32)
    body = p.labels.sites.ids
    rot = quat_to_mat(state[:,3:7])
    actual = p.kin.forward(state[:,:3], rot, state[:,:3]*0, state[:,:3]*0, state[:,7:], state[:,7:]*0)[0]
    target = p.motion.bodies(torch.arange(start+1,stop+1))[0]
    def arms(q):
        return np.abs(np.diff(q[:,20:], axis=0)).mean()/CONTROL_DT
    result = dict(clip=p.name, start=start, stop=stop, survived=int(not failed),
                  arm_rad_s=arms(x), ref_arm_rad_s=arms(ref),
                  joint_rmse_rad=np.sqrt(np.square(x[:,7:]-ref[:,7:]).mean()),
                  link_cm=100*(actual[:,body]-target[:,body]).norm(dim=-1).mean().item(),
                  base_xy_cm=100*np.linalg.norm(x[:,:2]-ref[:,:2], axis=-1).mean(),
                  double=real.all(1).mean(), ref_double=active.all(1).mean(),
                  f1=2*paired.sum()/max(1,real.sum()+active.sum()),
                  gap_cm=100*gap[paired].mean() if paired.any() else None,
                  within_10cm=(paired & (gap < .10)).sum()/max(1,active.sum()))
    if frames is not None:
        def soles(pose):
            q = torch.as_tensor(pose, dtype=torch.float32)
            site = p.labels.sites
            pos, rot, _, _ = p.kin.forward(q[:, :3], quat_to_mat(q[:, 3:7]),
                                          q[:, :3] * 0, q[:, :3] * 0, q[:, 7:], q[:, 7:] * 0)
            feet = site.ids[:2]
            centers = pos[:, feet, None] + site.xyz[:2] @ rot[:, feet].transpose(-1, -2)
            return (centers[..., 2] - site.r[:2]).amin(-1).numpy()

        err = x[:, 7:] - ref[:, 7:]
        wrist = [i for i, name in enumerate(p.robot.joint_names) if "wrist" in name]
        low, low_ref = soles(x), soles(ref)
        result.update(leg_rmse_rad=np.sqrt(np.square(err[:, :12]).mean()),
                      wrist_rmse_rad=np.sqrt(np.square(err[:, wrist]).mean()),
                      sole_p95_cm=100 * np.quantile(low, .95), ref_sole_p95_cm=100 * np.quantile(low_ref, .95),
                      both_soles_below_5mm=(low < .005).all(1).mean(),
                      ref_both_soles_below_5mm=(low_ref < .005).all(1).mean())
    if p.box:
        box = p.scene_box[0].numpy()
        normal = np.array([-np.sin(box[6]), np.cos(box[6])])
        normal *= np.sign((p.pose[-1,:2]-box[:2]) @ normal)
        delta = x[:,:2]-box[:2]
        axis = delta @ normal
        over = np.abs(axis) < box[4]
        across = delta @ np.array([-normal[1], normal[0]])
        result["crossed"] = int(not failed and axis[0] < -box[4] and over.any()
                                and np.abs(across[over]).max() < box[3] and axis[-1] > box[4]+.2
                                and x[over,2].max() > 1.15 and x[-1,2] > .6 and tilt[-1] > .65)
    return result


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--clips", type=Path, default=Path("tmp/acp/clips"))
    ap.add_argument("--acp-encoder", choices=("contact", "reference"), default="contact")
    ap.add_argument("--straight-panel", type=Path,
                    help="Evaluate only the 16 straight segments from the prior C measurements.csv")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    with contextlib.redirect_stdout(io.StringIO()):
        p = Player(SimpleNamespace(**vars(args), terrain="box58", clip=None, start_frame=None))
    rows = defaultdict(list)
    if args.straight_panel:
        with args.straight_panel.open() as stream:
            segments = [row for row in csv.DictReader(stream) if row["tag"] == "C" and int(row["index"]) > 0]
        if {int(row["index"]) for row in segments} != set(range(1, 17)) or len(segments) != 16:
            raise ValueError("Expected the 16 fixed C straight segments")
        for row in segments:
            p.box, p.index = 0, p.clips[0].index(row["name"])
            start = int(row["start"])
            with contextlib.redirect_stdout(io.StringIO()):
                p.load(start)
            rows["straight"].append(evaluate(p, True, (start, start + int(row["length"]))))
    else:
        for box, name in panel(p):
            p.box, p.index = box, p.clips[box].index(name)
            with contextlib.redirect_stdout(io.StringIO()):
                p.load()
            if box:
                rows["approach"].append(evaluate(p, False))
            rows["full" if box else "flat"].append(evaluate(p, True))
    summary = {}
    for mode, items in rows.items():
        stats = summary[mode] = {"n": len(items)}
        for key in items[0]:
            if key in ("clip", "start", "stop"):
                continue
            values = [r[key] for r in items if r[key] is not None]
            if key in ("survived","crossed"):
                stats[key] = sum(values)
            else:
                stats[key] = round(float(np.median(values)), 4) if values else None
        print(p.iteration, mode, stats, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(checkpoint=str(args.ckpt), iteration=p.iteration, encoder=p.encoder,
                                           summary=summary, rows=rows), default=float, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
