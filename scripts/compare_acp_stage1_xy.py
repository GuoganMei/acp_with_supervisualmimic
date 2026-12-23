"""Pair complete Stage 1 XY rollouts by clip. Bootstrap intervals describe clips, not training seeds."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np


def read_report(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def native(report):
    if report["stage"] != 1 or report["quick"]:
        raise ValueError("Use complete Stage 1 paired evaluations")
    samples = {}
    for row in report["trials"]:
        if row["mode"] != "native":
            continue
        key = row["task"], row["clip"]
        if key in samples:
            raise ValueError(f"Duplicate native clip {key}")
        samples[key] = row
    if not samples:
        raise ValueError("Missing paired clips")
    return samples


def compare(left, right):
    """Compare right minus left. Include falls, and avoid counting common_final a second time."""
    for key in ("terrain_goal", "iteration"):
        if left[key] != right[key]:
            raise ValueError(f"Different {key}")
    a, b = native(left), native(right)
    if a.keys() != b.keys():
        raise ValueError("Different clips")
    tasks = {}
    for task, count in sorted(Counter(k[0] for k in a).items()):
        rows = sorted(k for k in a if k[0] == task)
        success = "stable" if task == "flat" else "passed"
        x, y = (np.array([s[k][success] for k in rows], dtype=bool) for s in (a, b))
        tasks[task] = dict(count=count, metric=success, left=int(x.sum()), right=int(y.sum()),
                           gained=int((~x & y).sum()), lost=int((x & ~y).sum()))
    flat = sorted(k for k in a if k[0] == "flat")
    if not flat:
        raise ValueError("Missing paired flat clips")
    indices = np.random.default_rng(0).integers(len(flat), size=(10000, len(flat)))
    stats = {}
    for name in ("joint_rmse_rad", "arms_rmse_rad", "legs_rmse_rad", "mean_pose_rmse_rad", "slip_m_s", "mean_xy_m"):
        x, y = (np.array([s[k][name] for k in flat], dtype=float) for s in (a, b))
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError(f"Missing or nonfinite {name}")
        diff = y - x
        interval = np.quantile(diff[indices].mean(1), [.025, .975])
        stats[name] = dict(left=float(x.mean()), right=float(y.mean()), delta=float(diff.mean()),
                           lower=int((diff < 0).sum()), paired_clip_interval95=interval.tolist())
    return dict(iteration=left["iteration"], terrain_goal=left["terrain_goal"],
                policies=[r.get("policy", "contact") for r in (left, right)],
                sha256=[r["sha256"] for r in (left, right)], tasks=tasks, flat=stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = compare(read_report(args.left), read_report(args.right))
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(text + "\n")
    else:
        print(text)
