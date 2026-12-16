"""Audit the generated NPZ, telemetry and measured horizontal motion."""
import argparse
from collections import Counter
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from standing import metrics
from generate import FPS, MJCF, atomic_json, model_metadata, sha256
from t3_h5_to_npz import decode_future, verify_clip


def planar_motion(pos, quat):
    # 0.5 s centered differences reduce the effect of alternating footfalls.
    w, x, y, z = quat.T
    yaw = np.unwrap(np.arctan2(2*(w*z + x*y), 1-2*(y*y + z*z)))
    half = round(FPS/4)
    i = np.arange(len(pos))
    start, stop = (i-half).clip(0), (i+half).clip(max=len(pos)-1)
    scale = FPS/(stop-start)
    vx, vy = ((pos[stop, :2] - pos[start, :2])*scale[:, None]).T
    c, s = np.cos(yaw), np.sin(yaw)
    return vx*c + vy*s, vy*c - vx*s, (yaw[stop]-yaw[start])*scale


def audit(dst):
    index = json.loads((dst/"index.json").read_text())
    cfg = index["config"]
    names, _ = model_metadata(MJCF)
    frames = round(FPS*cfg["seconds"])
    clips = index["clips"]
    if (not index["complete"] or cfg != json.loads((dst/"config.json").read_text())
            or index["mjcf_sha256"] != sha256(MJCF) or names != index["joint_names"]
            or len(clips) != cfg["clips"] or index["total_frames"] != len(clips)*frames
            or {dst/c["file"] for c in clips} != set((dst/"clips").glob("*.npz"))):
        raise ValueError("Dataset manifest mismatch")
    seconds, modes, counts, present = Counter(), Counter(), Counter(), Counter()
    bins = [0, 0.1, 0.3, 0.6, 0.9, 1.2, 1.5, np.inf]
    hist = np.zeros(len(bins)-1, dtype=int)
    exceptions = []
    tree = ET.parse(MJCF)
    limits = np.array([np.fromstring(tree.find(f".//worldbody//joint[@name='{name}']").get("range"), sep=" ")
                       for name in names])
    maximum = np.zeros(len(names))
    outside = np.zeros(len(names), dtype=int)
    outside_frames = 0
    revisions = revisions_1mm = 0
    largest_revision = 0.
    mm = cfg.get("motion_format", "ordinary") == "motion_matching"
    pairs = confirmed = 0
    max_step = 0.
    z_min, z_max = np.inf, -np.inf
    peak = Counter()
    for i, clip in enumerate(clips):
        verify_clip(dst, clip, names, arrays=True)
        if clip["index"] != i or clip["frames"] != frames:
            raise ValueError(clip["file"])
        with np.load(dst/clip["input"]) as d:
            pad, control = d["pad"], d["control"]
        if (pad.shape != (frames, 7) or control.shape != (frames, 7)
                or not np.isfinite(pad).all() or not np.isfinite(control).all()
                or np.abs(pad[:, :6]).max() > 1 or not np.isin(control[:, 3], [0, 1, 2]).all()):
            raise ValueError(clip["input"])
        with np.load(dst/clip["file"]) as d:
            pos, quat = d["body_pos_w"], d["body_quat_w"]
            if pos.shape != (frames, 1, 3) or quat.shape != (frames, 1, 4):
                raise ValueError(clip["file"])
            if mm != ("mm_future" in d) or mm != (clip.get("motion_format") == "motion_matching"):
                raise ValueError(f"Motion format mismatch: {clip['file']}")
            if mm:
                xy = decode_future(d, pos[:, 0])[:, :, :2]
                # Same absolute time t+10, reissued at t+1 with nine ticks remaining.
                delta = np.linalg.norm(xy[:-1, 9] - xy[1:, 8], axis=-1)
                revisions += int((delta > 1e-4).sum())
                revisions_1mm += int((delta > 1e-3).sum())
                largest_revision = max(largest_revision, float(delta.max()))
            joints = d["joint_pos"]
            over = np.maximum(limits[:, 0]-joints, joints-limits[:, 1])
            outside += (over > 0).sum(0)
            maximum = np.maximum(maximum, over.max(0))
            outside_frames += int((over > 0).any(1).sum())
            max_step = max(max_step, float(np.linalg.norm(np.diff(pos[:, 0], axis=0), axis=1).max()))
            z_min = min(z_min, float(pos[:, 0, 2].min()))
            z_max = max(z_max, float(pos[:, 0, 2].max()))
            f, l, yaw = planar_motion(pos[:, 0], quat[:, 0])
        speed = np.hypot(f, l)
        hist += np.histogram(speed, bins)[0]
        for mode, name in enumerate(("yaw_rate", "heading", "face_and_go")):
            modes[name] += int((control[:, 3] == mode).sum())
        masks = dict(forward=f > .2, reverse=f < -.2,
                     left=(l > .2) & (abs(f) < .15), right=(l < -.2) & (abs(f) < .15),
                     arc_left=(f > .2) & (yaw > .2), arc_right=(f > .2) & (yaw < -.2),
                     pivot_left=(speed < .15) & (yaw > .3), pivot_right=(speed < .15) & (yaw < -.3))
        for key, mask in masks.items():
            seconds[key] += int(mask.sum())
            present[key] += int(mask.sum() >= FPS)
        events = clip["events"]
        for j, (a, b, k) in enumerate(events[:-1]):
            if k == "stop" and events[j+1][2] == "restart":
                pairs += 1
                end = events[j+1][1]
                if speed[max(0,a-30):a].max() > .2 and speed[a:b].min() < .15 and speed[b:end].max() > .2:
                    confirmed += 1
        counts.update(k for a, b, k in events)
        if cfg.get("standing_only"):
            stats = metrics(pos[:, 0], quat[:, 0], joints, FPS)
            if pad.any() or any(not stats[k] <= v for k, v in cfg["standing"]["limits"].items()):
                raise ValueError(f"Unsettled standing: {clip['file']} {stats}")
            for key, value in stats.items():
                peak[key] = max(peak[key], value)
            continue
        for label, sign in (("side_left", 1), ("side_right", -1)):
            if not any(b-a >= FPS and np.mean(l[a+40:b])*sign > .15 for a, b, k in events if k == label):
                exceptions.append([i, label])
    report = dict(clips=len(clips), frames=frames*len(clips), hours=len(clips)*frames/FPS/3600,
                  stop_restart_pairs=pairs, measured_stop_restart=confirmed,
                  pelvis_height_m=[z_min, z_max], max_pelvis_step_m=max_step,
                  frames_outside_mjcf=outside_frames,
                  joint_limits={name: dict(frames=int(num), max_excess_deg=round(float(np.degrees(err)), 5))
                                for name, num, err in zip(names, outside, maximum) if num},
                  planned_events=dict(counts), mode_hours={k: round(v/FPS/3600, 4) for k, v in modes.items()},
                  measured_hours={k: round(v/FPS/3600, 4) for k, v in seconds.items()},
                  clips_with_one_second=dict(present), side_segment_exceptions=exceptions,
                  speed_hours={str(b): round(float(v)/FPS/3600, 4) for b, v in zip(bins, hist)})
    if mm:
        report["mm_xy_revision"] = dict(horizon_ticks=10, pairs=(frames-1)*len(clips),
                                        above_0_1_mm=revisions, above_1_mm=revisions_1mm, max_m=largest_revision)
    if peak:
        report["standing_peaks"] = dict(peak)
        report["unique_payloads"] = len({row["sha256"] for row in clips})
    atomic_json(dst/"coverage.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    audit(parser.parse_args().out)
