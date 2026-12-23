from __future__ import annotations

import argparse
import fcntl
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

# Standalone generators run without an installed PartyMimic or Torch.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from partymimic.mm_format import MM_VERSIONS, decode_future, encode_future

VERSION = 1
FPS = 50.0
FIELDS = {"root_pos_w": 3, "root_quat_w": 4, "joint_pos": 27}


def text(value) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def signature(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".converting-", suffix=".json")
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def model_metadata(path: Path) -> tuple[list[str], str]:
    tree = ET.parse(path)
    if tree.findall(".//include"):
        raise ValueError("Pass the self-contained T3 MJCF, without include elements")
    world = tree.getroot().find("worldbody")
    if world is None:
        raise ValueError("MJCF is missing worldbody")
    roots = [b for b in world.findall("body") if b.find("freejoint") is not None
             or any(j.get("type") == "free" for j in b.findall("joint"))]
    if len(roots) != 1:
        raise ValueError("Expected one free-joint root body")
    names = [j.attrib["name"] for j in roots[0].iter("joint") if j.get("type", "hinge") != "free"]
    if len(names) != 27 or len(set(names)) != 27:
        raise ValueError("Expected 27 unique T3 hinge joints")
    return names, roots[0].attrib["name"]


def joint_order(values, expected: list[str]) -> list[int]:
    names = [text(n) for n in values]
    if len(names) != len(expected) or set(names) != set(expected):
        raise ValueError("H5 joint_names do not match the T3 MJCF")
    return [names.index(n) for n in expected]


def choose_cache(source: Path, cache_dir: Path | None, root: str) -> Path | None:
    import h5py

    if cache_dir is None:
        return None
    current, legacy = [], []
    for candidate in sorted(cache_dir.glob(source.stem + "_*.h5")):
        with h5py.File(candidate, "r") as file:
            if (text(file.attrs.get("format", "")) != "supermimic_processed_motion"
                    or file.attrs.get("format_version") != 1 or not file.attrs.get("complete", False)):
                continue
            settings = json.loads(text(file.attrs["settings"]))
            source_name = settings.get("source_path", text(file.attrs.get("source_path", "")))
            if (source_name != str(source) or settings.get("fps") != FPS
                    or settings.get("quaternion_order") != "wxyz" or settings.get("root_body_name") != root):
                continue
            if settings.get("source_signature") == signature(source):
                current.append(candidate)
            elif "source_signature" not in settings and "source_sha256" in settings:
                legacy.append((candidate, settings["source_sha256"]))
    if current:
        return max(current, key=lambda p: p.stat().st_mtime_ns)
    if legacy:
        digest = sha256(source)
        matches = [p for p, saved in legacy if saved == digest]
        if matches:
            return max(matches, key=lambda p: p.stat().st_mtime_ns)
    return None


def cache_clips(path: Path, names: list[str]):
    import h5py

    with h5py.File(path, "r") as file:
        order = joint_order(file["joint_names"][:], names)
        motion_names = [text(n) for n in file["motion_names"][:]]
        starts, lengths = file["starts"][:], file["lengths"][:]
        frames = int(file.attrs["total_frames"])
        if (starts.dtype.kind not in "iu" or lengths.dtype.kind not in "iu"
                or starts.ndim != 1 or lengths.shape != starts.shape or len(starts) != len(motion_names)
                or len(set(motion_names)) != len(motion_names) or not len(starts)
                or np.any(lengths < 2) or not np.array_equal(starts, np.cumsum(np.r_[0, lengths[:-1]]))
                or int(lengths.sum()) != frames):
            raise ValueError(f"Invalid cache clip boundaries: {path}")
        for key, width in FIELDS.items():
            if file[key].shape != (frames, width):
                raise ValueError(f"Invalid cache field shape: {path}:{key}")
        arrays = {key: file[key][:] for key in FIELDS}
        for name, start, length in zip(motion_names, starts, lengths, strict=True):
            a, b = int(start), int(start + length)
            yield name, arrays["root_pos_w"][a:b], arrays["root_quat_w"][a:b], arrays["joint_pos"][a:b][:, order]


def raw_clips(path: Path, names: list[str]):
    import h5py

    with h5py.File(path, "r") as file:
        groups = []

        def visit(name, group):
            if isinstance(group, h5py.Group) and any(k in group for k in ("root_trans", "root_wxyz", "dof_pos")):
                groups.append((name, group))

        visit("", file)
        file.visititems(visit)
        if not groups:
            raise ValueError(f"No motion groups in {path}")
        for name, group in groups:
            for owner in (file, group):
                for key, expected in (("quaternion_order", "wxyz"), ("root_quaternion_order", "wxyz"),
                                      ("root_position_unit", "meters"), ("joint_angle_unit", "radians")):
                    if key in owner.attrs and text(owner.attrs[key]) != expected:
                        raise ValueError(f"{path}:{name}: unexpected {key}")
            rates = [float(np.asarray(o["fps"][()]).item()) for o in (file, group) if "fps" in o]
            rates += [float(o.attrs["fps"]) for o in (file, group) if "fps" in o.attrs]
            if not rates or any(rate != FPS for rate in rates):
                raise ValueError(f"{path}:{name}: expected explicit 50 Hz data")
            order = joint_order(group["joint_names"][:], names)
            yield name, group["root_trans"][:], group["root_wxyz"][:], group["dof_pos"][:][:, order]


def validate_arrays(pos, quat, joints) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos, quat, joints = (np.asarray(a, dtype=np.float32) for a in (pos, quat, joints))
    frames = len(pos)
    if frames < 2 or pos.shape != (frames, 3) or quat.shape != (frames, 4) or joints.shape != (frames, 27):
        raise ValueError("Motion requires >=2 frames with root xyz, wxyz and 27 joint angles")
    if not all(np.isfinite(a).all() for a in (pos, quat, joints)):
        raise ValueError("Motion contains nonfinite values")
    norms = np.linalg.norm(quat, axis=-1, keepdims=True)
    if np.any(norms < 1e-8) or np.max(np.abs(norms - 1)) > 0.01:
        raise ValueError("Invalid root quaternion norm")
    return pos, quat / norms, joints


def verify_clip(directory: Path, clip: dict, names: list[str], arrays: bool = False) -> None:
    path = directory / clip["file"]
    payload = path.read_bytes()
    if len(payload) != clip["bytes"] or hashlib.sha256(payload).hexdigest() != clip["sha256"]:
        raise ValueError(f"Output checksum mismatch: {path}")
    if arrays:
        with np.load(io.BytesIO(payload), allow_pickle=False) as data:
            if data["joint_names"].tolist() != names or float(data["fps"].item()) != FPS:
                raise ValueError(f"Output metadata mismatch: {path}")
            pos, quat, joints = validate_arrays(data["body_pos_w"][:, 0], data["body_quat_w"][:, 0], data["joint_pos"])
            if len(pos) != clip["frames"]:
                raise ValueError(f"Output frame count mismatch: {path}")
            if clip.get("motion_format") == "motion_matching":
                if (data["motion_format"].item() != "motion_matching"
                        or data["mm_version"].item() != clip["mm_version"]):
                    raise ValueError(f"Invalid motion matching metadata: {path}")
                decode_future(data, pos)


def write_clip(output: Path, category: str, names: list[str], item, *, mm_future=None,
               mm_precision="mixed", velocity_command=None) -> tuple[dict, np.ndarray, np.ndarray]:
    motion, pos, quat, joints = item
    pos, quat, joints = validate_arrays(pos, quat, joints)
    label = re.sub(r"[^a-zA-Z0-9_-]", "_", motion.split("%")[-1])[:80]
    key = hashlib.sha256(motion.encode()).hexdigest()[:16]
    relative = f"clips/{category}__{label}__{key}.npz"
    target = output / relative
    buffer = io.BytesIO()
    extra = {}
    if mm_future is not None:
        if mm_future.shape != (len(pos), 11, 34):
            raise ValueError("Expected mm_future[T,11,34]")
        future = np.asarray(mm_future, dtype=np.float32).copy()
        flat = future.reshape(-1, 34)
        flat[:, 3:7] = validate_arrays(flat[:, :3], flat[:, 3:7], flat[:, 7:])[1]
        extra = encode_future(future, pos, mm_precision)
    if velocity_command is not None:
        command = np.asarray(velocity_command, dtype=np.float32)
        if command.shape != (len(pos), 3) or not np.isfinite(command).all():
            raise ValueError("Expected finite velocity_command[T,3]")
        extra["velocity_command"] = command
    np.savez(buffer, **extra, fps=np.array([FPS], dtype=np.float32), joint_pos=joints,
             body_pos_w=pos[:, None], body_quat_w=quat[:, None], joint_names=np.asarray(names))
    payload = buffer.getvalue()
    fd, temporary = tempfile.mkstemp(dir=target.parent, prefix=".converting-", suffix=".npz")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
        os.replace(temporary, target)
    finally:
        Path(temporary).unlink(missing_ok=True)
    clip = {"file": relative, "source_motion": motion, "frames": len(pos),
            "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    if mm_future is not None:
        clip.update(motion_format="motion_matching", mm_version=extra["mm_version"], mm_precision=mm_precision)
    verify_clip(output, clip, names, arrays=True)
    return clip, joints.min(0), joints.max(0)


def write_clips(iterator, output: Path, category: str, names: list[str], workers: int):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for item in iterator:
            pending.append(pool.submit(write_clip, output, category, names, item))
            if len(pending) >= workers * 2:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def convert(source_dir: Path, cache_dir: Path | None, output: Path, mjcf: Path, workers: int = 8) -> dict:
    output.parent.mkdir(parents=True, exist_ok=True)
    with (output.parent / f".{output.name}.conversion.lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        return _convert(source_dir, cache_dir, output, mjcf, workers)


def _convert(source_dir: Path, cache_dir: Path | None, output: Path, mjcf: Path, workers: int) -> dict:
    if workers < 1:
        raise ValueError("workers must be positive")
    sources = sorted(source_dir.resolve().glob("*.h5"))
    if not sources:
        raise ValueError(f"No H5 files in {source_dir}")
    names, root = model_metadata(mjcf)
    config = {"version": VERSION, "robot": "t3_27dof", "joint_names": names, "root_body_name": root,
              "fps": FPS, "quaternion_order": "wxyz", "position_unit": "meters", "joint_angle_unit": "radians",
              "source_dir": str(source_dir.resolve()), "sources": [p.name for p in sources]}
    config_path = output / "conversion.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Output belongs to a different conversion; use a new output directory")
    if not config_path.exists() and output.exists() and any(output.iterdir()):
        raise ValueError("Output must be empty or contain matching conversion.json")
    output.mkdir(parents=True, exist_ok=True)
    (output / "clips").mkdir(exist_ok=True)
    for path in output.rglob(".converting-*"):
        if path.is_file():
            path.unlink()
    atomic_json(config_path, config)
    all_clips, source_reports = [], []
    for source in sources:
        before = signature(source)
        cache = choose_cache(source, cache_dir, root)
        identity = {"source": str(source), "source_signature": before,
                    "cache": str(cache) if cache else None, "cache_signature": signature(cache) if cache else None}
        report_path = output / "sources" / (source.stem + ".json")
        report = json.loads(report_path.read_text()) if report_path.exists() else None
        if report and report["identity"] != identity:
            raise ValueError(f"Source or cache changed for {source.name}; use a new output directory")
        if report and report["identity"] == identity:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(lambda c: verify_clip(output, c, names), report["clips"]))
            print(f"Reuse {source.name}: {len(report['clips'])} verified clips", flush=True)
        else:
            report = {"identity": identity, "clips": [], "joint_min": None, "joint_max": None}
            iterator = cache_clips(cache, names) if cache else raw_clips(source, names)
            print(f"Convert {source.name} from {cache.name if cache else 'raw H5'}", flush=True)
            for index, (clip, lo, hi) in enumerate(write_clips(iterator, output, source.stem, names, workers), 1):
                report["clips"].append(clip)
                report["joint_min"] = lo.tolist() if report["joint_min"] is None else np.minimum(report["joint_min"], lo).tolist()
                report["joint_max"] = hi.tolist() if report["joint_max"] is None else np.maximum(report["joint_max"], hi).tolist()
                if index % 1000 == 0:
                    print(f"  {source.stem}: {index} clips", flush=True)
            if not report["clips"]:
                raise ValueError(f"No clips converted from {source}")
            if signature(source) != before or (cache and signature(cache) != identity["cache_signature"]):
                raise RuntimeError(f"Source changed during conversion: {source}")
            atomic_json(report_path, report)
        all_clips.extend(report["clips"])
        source_reports.append({"source": source.name, "cache": identity["cache"], "clips": len(report["clips"]),
                               "frames": sum(c["frames"] for c in report["clips"])})
    expected = {c["file"] for c in all_clips}
    if len(expected) != len(all_clips) or expected != {str(p.relative_to(output)) for p in (output / "clips").glob("*.npz")}:
        raise ValueError("Output filenames collide or output contains unexpected clips")
    frames = sum(c["frames"] for c in all_clips)
    manifest = {**config, "complete": True, "mjcf_sha256": sha256(mjcf), "num_clips": len(all_clips),
                "total_frames": frames, "hours": frames / FPS / 3600,
                "bytes": sum(c["bytes"] for c in all_clips), "datasets": source_reports, "clips": all_clips}
    atomic_json(output / "index.json", manifest)
    print(json.dumps({k: manifest[k] for k in ("complete", "num_clips", "total_frames", "hours", "bytes")}), flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mjcf", type=Path, default=Path(__file__).resolve().parents[2] / "assets/t3_27dof/t3_27.xml")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.verify_only:
        manifest = json.loads((args.out / "index.json").read_text())
        if not manifest.get("complete"):
            raise ValueError("Dataset is incomplete")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(lambda c: verify_clip(args.out, c, manifest["joint_names"], arrays=True), manifest["clips"]))
        print(f"Verified {manifest['num_clips']} clips, {manifest['total_frames']} frames", flush=True)
    else:
        if args.source_dir is None:
            parser.error("--source-dir is required for conversion")
        convert(args.source_dir, args.cache_dir, args.out, args.mjcf, args.workers)


if __name__ == "__main__":
    main()
