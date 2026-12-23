"""Check the Stage 1 labels against independent event logic and MuJoCo distances."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from partymimic.acp.geometry import BODIES, geom_groups
from partymimic.acp.labels import Labels, MIN_HOLD, WINDOW
from partymimic.kinematics import Kinematics
from partymimic.motion import MotionLib
from partymimic.robot import get_robot
from partymimic.rotations import mat_to_quat
from tools.data.box58_fk import Geometry


def check_events(active, index, offset):
    counts = []
    for mask, idx in zip(active.T, index.T):
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        starts = edges[::2]
        assert (edges[1::2] - starts >= MIN_HOLD).all()
        counts.append(len(starts))
        n = len(mask)
        t = np.arange(n)
        onset = np.r_[starts, n][np.searchsorted(starts, t, side="right")]
        valid = (onset < n) & (onset <= t + WINDOW)
        np.testing.assert_array_equal(idx, np.where(valid, onset + offset, -1))
    return counts


@torch.no_grad()
def audit(clips, device):
    robot = get_robot("t3_27dof")
    m = MotionLib.from_dir(str(clips), robot, Kinematics(robot, device), device)
    m.set_terrain(str(clips))
    m.load_velocity_commands(str(clips))
    labels = Labels(robot, m)
    active, points, index = (x.cpu().numpy() for x in (labels.active, labels.xyz, labels.next))
    boxes = json.loads((clips / "terrain.json").read_text())
    g = Geometry()
    groups = geom_groups(g.m)
    ids = [np.flatnonzero(groups == k) for k in range(9)]
    counts = np.zeros(9, dtype=int)
    gap = [[], [], []]
    coverage = np.zeros(9, dtype=int)
    nbox = 0
    for name, s, n in zip(m.names, m.clip_start.tolist(), m.clip_len.tolist(), strict=True):
        sl = slice(s, s+n)
        counts += check_events(active[sl], index[sl], s)
        high = active[sl] & (points[sl, :, 2] > .3)
        assert np.all(np.abs(points[sl, :, 2][active[sl] & ~high]) < .001)
        if not boxes[name]:
            assert not high.any() and not active[sl, 2:].any(), name
            continue
        nbox += 1
        b, = boxes[name]
        g.place(b)
        x, y, z = (points[sl][high] - b[:3]).T
        c, sn = np.cos(b[6]), np.sin(b[6])
        assert (np.abs(c*x + sn*y) < b[3]+.001).all()
        assert (np.abs(c*y - sn*x) < b[4]+.001).all()
        assert (np.abs(z - b[5]) < .001).all()
        assert high[:, [0,1,4,5]].any(0).all(), name
        coverage += high.any(0)
        qpos = torch.cat((m.root_p[sl], mat_to_quat(m.root_R[sl]), m.q[sl]), -1).cpu().numpy()
        for t in np.flatnonzero(high.any(1)):
            g.update(qpos[t])
            for k in np.flatnonzero(high[t, :6]):
                d = min(mj.mj_geomDistance(g.m, g.d, int(i), g.box, .1, None) for i in ids[k])
                gap[k//2].append(d)
                assert -.04 < d < .031, (name, t, BODIES[k], d)
    return dict(labels.report, clips=len(m.names), box_clips=nbox,
                events=dict(zip(BODIES, counts.tolist())),
                box_coverage=dict(zip(BODIES, coverage.tolist())),
                box_gap_mm_min_median_max={
                    name: np.round(1000*np.percentile(vals, [0,50,100]), 3).tolist()
                    for name, vals in zip(("feet","knees","hands"),gap) if vals})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    print(json.dumps(audit(args.clips, args.device), indent=2))
