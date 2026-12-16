"""Adapt recorded MM current poses and MotionBricks stairs without changing either source.

Run on the data host. Outputs standard 50 Hz PartyMimic NPZ clips and a complete
clip-stem -> terrain-box mapping, including explicit empty entries for flat clips.
MM previews can change on subsequent runtime ticks: only windows[:, 0] is the
realized timeline. --motion-format motion_matching preserves windows[:, 1:] for
the policy without counting previews as extra frames. Stairs stay ordinary.
"""
from __future__ import annotations

import argparse
import collections
import fcntl
import json
from pathlib import Path

import h5py
import numpy as np

from t3_h5_to_npz import (
    FPS, atomic_json, joint_order, model_metadata, sha256, signature, text,
    MM_VERSIONS, validate_arrays, verify_clip, write_clip,
)

VERSION = 1
COORDINATES = "right-handed,z-up,x-forward,y-left"


def resample(pos, quat, joints, src_fps: float):
    """Linear position/joint interpolation and shortest-arc quaternion SLERP."""
    pos, quat, joints = validate_arrays(pos, quat, joints)
    if not np.isfinite(src_fps) or src_fps <= 0:
        raise ValueError("Invalid source fps")
    if src_fps == FPS:
        return pos, quat, joints
    duration = (len(pos) - 1) / src_fps
    count = int(np.floor(duration * FPS + 1e-9)) + 1
    t = np.arange(count, dtype=np.float64) * src_fps / FPS
    lo = np.minimum(t.astype(np.int64), len(pos) - 2)
    a = np.clip(t - lo, 0, 1)[:, None]
    p = pos[lo] * (1 - a) + pos[lo + 1] * a
    j = joints[lo] * (1 - a) + joints[lo + 1] * a
    q0, q1 = quat[lo].astype(np.float64), quat[lo + 1].astype(np.float64)
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0, -q1, q1)
    dot = np.clip(np.abs(dot), 0, 1)
    angle = np.arccos(dot)
    den = np.maximum(np.sin(angle), 1e-12)
    q_slerp = np.sin((1 - a) * angle) / den * q0 + np.sin(a * angle) / den * q1
    q_linear = (1 - a) * q0 + a * q1
    q = np.where(dot > 0.9995, q_linear, q_slerp)
    return validate_arrays(p, q, j)


def error_reason(name: str, group, direct_errors: set[str]) -> str | None:
    if text(group.attrs.get("quality_status", "")).lower() == "error":
        return "quality_status=error"
    if text(group.attrs.get("source_quality_status", "")).lower() == "error":
        return "source_quality_status=error (including inherited mirror)"
    if name.endswith("_M.bvh") and name[:-6] + ".bvh" in direct_errors:
        return "mirror of quality_status=error"
    return None


def terrain_boxes(group) -> list[list[float]]:
    """Read already-transformed world boxes; reject unsupported geometry."""
    terrain = group["terrain"]
    if (text(terrain.attrs.get("schema", "")) != "motionbricks-stair-boxes/1"
            or not bool(terrain.attrs.get("coordinates_already_transformed", False))
            or text(terrain.attrs.get("units", "")) != "m"):
        raise ValueError("Expected already-transformed MotionBricks world terrain in meters")
    center, half, quat = (np.asarray(terrain[k][:], dtype=np.float64)
                          for k in ("box_center", "box_half_extents", "box_quaternion_wxyz"))
    n = len(center)
    if not 1 <= n <= 16 or center.shape != (n, 3) or half.shape != (n, 3) or quat.shape != (n, 4):
        raise ValueError("Invalid box geometry or more than PartyMimic's 16 boxes")
    if not all(np.isfinite(x).all() for x in (center, half, quat)) or np.any(half <= 0):
        raise ValueError("Nonfinite or nonpositive box geometry")
    if not np.allclose(np.linalg.norm(quat, axis=-1), 1, atol=1e-6):
        raise ValueError("Invalid box quaternion")
    if not np.allclose(quat[:, 1:3], 0, atol=1e-7):
        raise ValueError("PartyMimic terrain supports upright boxes only")
    if (not np.allclose(terrain["ground_plane_normal"][:], [0, 0, 1])
            or float(terrain["ground_plane_offset"][()]) != 0):
        raise ValueError("Expected the existing z=0 support plane")
    if not np.allclose(terrain["box_size"][:], half * 2, atol=1e-6):
        raise ValueError("Box full/half sizes disagree")
    yaw = 2 * np.arctan2(quat[:, 3], quat[:, 0])
    yaw = np.arctan2(np.sin(yaw), np.cos(yaw))
    return np.column_stack((center, half, yaw)).tolist()


def clip_diagnostics(pos, joints, fps: float) -> dict:
    return {
        "root_z_range_m": [float(pos[:, 2].min()), float(pos[:, 2].max())],
        "max_root_step_m": float(np.linalg.norm(np.diff(pos, axis=0), axis=-1).max()),
        "max_joint_step_rad": float(np.abs(np.diff(joints, axis=0)).max()),
        "timeline_seconds": (len(pos) - 1) / fps,
    }


def verify_output(output: Path, model: Path) -> dict:
    """Read every exported clip, check checksums and exact terrain/name coverage."""
    index = json.loads((output / "index.json").read_text())
    names, root = model_metadata(model)
    if not index.get("complete") or index["joint_names"] != names or index["root_body_name"] != root:
        raise ValueError("Incomplete dataset or different robot model")
    if sha256(model) != index["mjcf_sha256"]:
        raise ValueError("Robot model changed")
    if sha256(output / "clips/terrain.json") != index["terrain_sha256"]:
        raise ValueError("Terrain checksum mismatch")
    expected = {row["file"] for row in index["clips"]}
    actual = {str(p.relative_to(output)) for p in (output / "clips").glob("*.npz")}
    if len(expected) != len(index["clips"]) or expected != actual:
        raise ValueError("Output clip list mismatch")
    terrain = json.loads((output / "clips/terrain.json").read_text())
    if set(terrain) != {Path(c["file"]).stem for c in index["clips"]}:
        raise ValueError("Terrain keys must exactly match all NPZ stems")
    frames, terrain_clips = 0, 0
    for row in index["clips"]:
        verify_clip(output, row, names, arrays=True)
        boxes = np.asarray(terrain[Path(row["file"]).stem], dtype=float).reshape(-1, 7)
        if len(boxes) > 16 or not np.isfinite(boxes).all() or np.any(boxes[:, 3:6] <= 0):
            raise ValueError(f"Invalid output terrain: {row['file']}")
        if bool(len(boxes)) != (row["source_dataset"] == "motionbricks_stairs"):
            raise ValueError("Flat/stairs terrain assignment mismatch")
        if row.get("quality_status") == "error" or row.get("source_quality_status") == "error":
            raise ValueError("Error motion leaked into the output")
        terrain_clips += bool(len(boxes))
        frames += row["frames"]
    if frames != index["total_frames"] or len(expected) != index["num_clips"]:
        raise ValueError("Output frame count mismatch")
    report = {"verified": True, "num_clips": len(expected), "total_frames": frames,
              "fps": FPS, "hours": frames / FPS / 3600, "terrain_clips": terrain_clips,
              "flat_clips": len(expected) - terrain_clips,
              "index_sha256": sha256(output / "index.json")}
    atomic_json(output / "verification.json", report)
    return report


def convert(mm_dir: Path, stairs_h5: Path, mm_package: Path, output: Path, model: Path,
            motion_format: str = "ordinary", mm_precision: str = "mixed") -> dict:
    output.parent.mkdir(parents=True, exist_ok=True)
    with (output.parent / f".{output.name}.conversion.lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        return _convert(mm_dir.resolve(), stairs_h5.resolve(), mm_package.resolve(), output, model, motion_format, mm_precision)


def _convert(mm_dir: Path, stairs_h5: Path, mm_package: Path, output: Path, model: Path,
             motion_format: str, mm_precision: str) -> dict:
    if motion_format not in ("ordinary", "motion_matching"):
        raise ValueError(f"Unknown motion format: {motion_format}")
    names, root = model_metadata(model)
    source_manifest = mm_dir / "manifest.json"
    mm = json.loads(source_manifest.read_text())
    package = json.loads(mm_package.read_text())
    robot = package["robot"]
    if (mm["fps"] != FPS or mm["points"] != 12 or robot["root_link"] != root
            or robot["quaternion_order"] != "wxyz" or robot["coordinates"] != COORDINATES
            or robot["units"] != "m,s,rad" or mm["package"] != package["package_id"]
            or package["timing"]["reference_hz"] != FPS):
        raise ValueError("Unexpected MM package/layout/coordinates/rate")
    order = joint_order(mm["joints"], names)
    if mm["joints"] != robot["joint_names"]:
        raise ValueError("MM manifest/package joint order differs")
    mm_names = [c["name"] for c in mm["clips"]]
    if (len(set(mm_names)) != len(mm_names)
            or any(Path(n).name != n for n in mm_names)
            or {p.stem for p in mm_dir.glob("*.npz")} != set(mm_names)):
        raise ValueError("MM source file list mismatch")
    for clip in mm["clips"]:
        path = mm_dir / f"{clip['name']}.npz"
        if sha256(path) != clip["sha256"]:
            raise ValueError(f"MM source checksum mismatch: {path}")
    before = signature(stairs_h5)
    config = {"version": VERSION, "robot": "t3_27dof", "fps": FPS,
              "mm_dir": str(mm_dir), "mm_manifest_sha256": sha256(source_manifest),
              "mm_package": str(mm_package), "mm_package_sha256": sha256(mm_package),
              "stairs_h5": str(stairs_h5), "stairs_signature": before,
              "stairs_sha256": sha256(stairs_h5), "mjcf_sha256": sha256(model),
              "converter_sha256": sha256(Path(__file__)),
              "motion_format": motion_format,
              "mm_timeline": "windows[:,0,:] at 50 Hz; no preview concatenation",
              "quality_filter": "exclude error and mirrors inherited from error; keep warning/unchecked",
              "terrain_transform": "none; already in root_trans world coordinates"}
    if motion_format == "motion_matching":
        config["mm_precision"] = mm_precision
    config_path = output / "conversion.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError("Input/configuration changed: use a new output directory")
    elif output.exists() and any(output.iterdir()):
        raise ValueError("Output must be empty or have matching conversion.json")
    output.mkdir(parents=True, exist_ok=True)
    (output / "clips").mkdir(exist_ok=True)
    if (output / "index.json").exists():
        verify_output(output, model)
        return json.loads((output / "index.json").read_text())
    atomic_json(config_path, config)
    terrain, rows, excluded = {}, [], []
    summaries = collections.defaultdict(lambda: {"clips": 0, "frames": 0, "source_frames": 0,
                                                "source_seconds": 0.0})

    def save(category, source_motion, pos, quat, joints, src_fps, metadata, boxes, mm_future=None):
        source_frames = len(pos)
        pos, quat, joints = resample(pos, quat, joints, src_fps)
        row, _, _ = write_clip(output, category, names, (source_motion, pos, quat, joints),
                               mm_future=mm_future, mm_precision=mm_precision)
        row.update(source_dataset=metadata.pop("source_dataset"), category=category,
                   source_fps=src_fps, source_frames=source_frames,
                   source_timeline_seconds=(source_frames - 1) / src_fps,
                   diagnostics=clip_diagnostics(pos, joints, FPS), **metadata)
        rows.append(row)
        terrain[Path(row["file"]).stem] = boxes
        st = summaries[category]
        st["clips"] += 1
        st["frames"] += len(pos)
        st["source_frames"] += source_frames
        st["source_seconds"] += source_frames / src_fps

    for clip in mm["clips"]:
        path = mm_dir / f"{clip['name']}.npz"
        if sha256(path) != clip["sha256"]:
            raise ValueError(f"MM source checksum mismatch: {path}")
        with np.load(path, allow_pickle=False) as data:
            windows, stable = data["windows"], data["stable"]
            if (windows.shape != (clip["ticks"], 12, 34) or not np.isfinite(windows).all()
                    or stable.shape != (clip["ticks"],) or stable.dtype != np.bool_):
                raise ValueError(f"Invalid MM windows/stable mask: {path}")
            current = windows[:, 0]
            future = None
            if motion_format == "motion_matching":
                future = windows[:, 1:, [*range(7), *(7 + i for i in order)]]
            metadata = {"source_dataset": "mm_landing_turn10", "source_file": str(path),
                        "source_sha256": clip["sha256"], "source_metadata": clip,
                        "stable_frames": int(stable.sum()), "stable_usage": "source stop label, not foot contact"}
            save("mm_" + clip["kind"], clip["name"], current[:, :3], current[:, 3:7],
                 current[:, 7:][:, order], FPS, metadata, [], future)
    print(f"MM: {len(rows)} clips converted", flush=True)

    with h5py.File(stairs_h5, "r") as file:
        if (text(file.attrs.get("robot_name", "")) != "T3_27dof"
                or text(file.attrs.get("coordinates", "")) != COORDINATES
                or text(file.attrs.get("quaternion", "")) != "wxyz"
                or text(file.attrs.get("units", "")) != "m,s,rad"
                or not bool(file.attrs.get("export_complete", False))):
            raise ValueError("Unexpected stairs coordinates/units or incomplete export")
        direct_errors = {n for n, g in file.items() if text(g.attrs.get("quality_status", "")) == "error"}
        for i, (name, group) in enumerate(file.items()):
            reason = error_reason(name, group, direct_errors)
            if reason:
                excluded.append({"source_motion": name, "reason": reason,
                                 "mirrored": bool(group.attrs.get("mirrored", False)),
                                 "frames": len(group["root_trans"])})
                continue
            fps = float(group["fps"][()])
            if fps != 30.0 or fps != float(file.attrs["fps"]):
                raise ValueError("Expected explicit matching 30 Hz stairs")
            kind = text(group.attrs["scene_type"])
            if kind not in ("stairs_up", "stairs_down") or kind != text(group["terrain"].attrs["type"]):
                raise ValueError("Unexpected or mismatched stairs category")
            order = joint_order(group["joint_names"][:], names)
            metadata = {"source_dataset": "motionbricks_stairs", "source_file": str(stairs_h5),
                        "quality_status": text(group.attrs["quality_status"]),
                        "source_quality_status": text(group.attrs.get("source_quality_status", "")),
                        "mirrored": bool(group.attrs["mirrored"]),
                        "collection_source_file": text(group.attrs["collection_source_file"]),
                        "scene_sha256": text(group.attrs["scene_sha256"])}
            save(kind, name, group["root_trans"][:], group["root_wxyz"][:],
                 group["dof_pos"][:][:, order], fps, metadata, terrain_boxes(group))
            if (i + 1) % 300 == 0:
                print(f"Stairs: inspected {i + 1}/{len(file)}", flush=True)
    if signature(stairs_h5) != before or sha256(source_manifest) != config["mm_manifest_sha256"]:
        raise RuntimeError("Source changed during conversion")
    if sha256(mm_package) != config["mm_package_sha256"]:
        raise RuntimeError("MM package changed during conversion")
    for row in rows:
        if row["source_dataset"] == "mm_landing_turn10" and sha256(Path(row["source_file"])) != row["source_sha256"]:
            raise RuntimeError("MM source changed during conversion")
    for st in summaries.values():
        st["hours"] = st["frames"] / FPS / 3600
    atomic_json(output / "excluded.json", excluded)
    atomic_json(output / "clips/terrain.json", terrain)
    frames = sum(row["frames"] for row in rows)
    manifest = {**config, "complete": True, "joint_names": names, "root_body_name": root,
                "quaternion_order": "wxyz", "coordinates": COORDINATES,
                "position_unit": "meters", "joint_angle_unit": "radians",
                "num_clips": len(rows), "total_frames": frames, "hours": frames / FPS / 3600,
                "terrain_sha256": sha256(output / "clips/terrain.json"),
                "num_excluded": len(excluded), "datasets": dict(summaries), "clips": rows}
    atomic_json(output / "index.json", manifest)
    verify_output(output, model)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mm-precision", choices=MM_VERSIONS, default="mixed")
    parser.add_argument("--motion-format", choices=("ordinary", "motion_matching"), default="ordinary")
    parser.add_argument("--mm-dir", type=Path)
    parser.add_argument("--stairs-h5", type=Path)
    parser.add_argument("--mm-package", type=Path, help="MM runtime package.json; validates root/units/layout")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mjcf", type=Path, default=Path(__file__).resolve().parents[2] / "assets/t3_27dof/t3_27.xml")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        report = verify_output(args.out, args.mjcf)
    else:
        if any(v is None for v in (args.mm_dir, args.stairs_h5, args.mm_package)):
            parser.error("--mm-dir, --stairs-h5 and --mm-package are required")
        index = convert(args.mm_dir, args.stairs_h5, args.mm_package, args.out, args.mjcf, args.motion_format, args.mm_precision)
        report = {k: index[k] for k in ("num_clips", "total_frames", "hours", "num_excluded", "datasets")}
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
