"""Generate T3 PartyMimic clips from the WBC motion matching SDK."""
import argparse
import math
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
SDK = HERE / "lib/mm_core"
MJCF = HERE.parent / "assets/t3_27dof/t3_27.xml"
sys.path.insert(0, str(HERE.parent / "tools/data"))
from t3_h5_to_npz import FPS, MM_VERSIONS, atomic_json, joint_order, model_metadata, sha256, write_clip


def commands(rng, frames):
    """Piecewise constant stick inputs. Bias towards forward travel with occasional stops."""
    plan = []
    while frames:
        count = min(frames, int(rng.integers(60, 201)))
        angle = rng.uniform(-math.pi, math.pi) if rng.random() < 0.35 else rng.uniform(-0.6, 0.6)
        speed = rng.uniform(0.4, 1.0)
        turn = rng.uniform(-0.8, 0.8) if rng.random() < 0.6 else 0.0
        axes = [speed * math.sin(angle), speed * math.cos(angle), turn]
        if plan and rng.random() < 0.12:
            axes = [0.0, 0.0, 0.0]
        plan.append([count, *axes])
        frames -= count
    return plan


FORMATS = ("ordinary", "motion_matching")


def unpack_poses(rows, order):
    """Order every point like the MJCF. Align quaternion signs along time and within each forecast."""
    poses = rows.reshape(len(rows), -1, 34)[:, :, [*range(7), *(7 + i for i in order)]]
    q = poses[:, :, 3:7]
    dots = (q[1:, 0] * q[:-1, 0]).sum(-1)
    q[1:, 0] *= np.cumprod(np.where(dots < 0, -1, 1))[:, None]
    dots = (q[:, 1:] * q[:, :-1]).sum(-1)
    q[:, 1:] *= np.cumprod(np.where(dots < 0, -1, 1), axis=1)[:, :, None]
    return poses[:, 0, :3], q[:, 0], poses[:, 0, 7:], poses[:, 1:] if poses.shape[1] > 1 else None


def rollout(process, plan, order, windows=False):
    request = [len(plan), *(value for segment in plan for value in segment)]
    process.stdin.write((" ".join(map(str, request)) + "\n").encode())
    process.stdin.flush()
    frames = sum(segment[0] for segment in plan)
    size = frames * 34 * (12 if windows else 1) * 8
    raw = process.stdout.read(size)
    if len(raw) != size:
        raise RuntimeError(f"mm_core returned {len(raw)} of {size} bytes")
    return unpack_poses(np.frombuffer(raw, dtype=np.float64).reshape(frames, -1), order)


def generate(output, package, clips, frames, seed, motion_format="ordinary", mm_precision="mixed"):
    windows = motion_format == "motion_matching"
    names, root = model_metadata(MJCF)
    rng = np.random.default_rng(seed)
    records = []
    arch = {"x86_64": "x86_64", "aarch64": "aarch64"}[platform.machine()]
    lib = SDK / "lib" / f"{arch}-linux-gnu" / "libmmr_core.a"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Use an empty output directory: {output}")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        binary = stage / "rollout"
        subprocess.run(["g++", "-std=c++17", "-O2", "-I", SDK / "include", HERE / "rollout.cpp",
                        lib, "-pthread", "-o", binary], check=True)
        (stage / "clips").mkdir()
        with subprocess.Popen([binary, package] + (["--windows"] if windows else []), stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            header = proc.stdout.readline().decode().split()
            if not header:
                raise RuntimeError(f"Cannot initialize runtime package {package}")
            order = joint_order(header, names)
            for i in range(clips):
                plan = commands(rng, frames)
                pos, quat, joints, future = rollout(proc, plan, order, windows)
                record, _, _ = write_clip(stage, "mm", names, (f"seed{seed}_{i:06d}", pos, quat, joints),
                                          mm_future=future, mm_precision=mm_precision)
                record["pad_segments"] = plan
                records.append(record)
                if (i+1) % 100 == 0:
                    print(f"{i+1}/{clips} clips", flush=True)
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError(f"rollout exited with {proc.returncode}")
        binary.unlink()
        manifest = dict(version=1, complete=True, robot="t3_27dof", fps=FPS, joint_names=names,
                        root_body_name=root, quaternion_order="wxyz", position_unit="meters",
                        joint_angle_unit="radians", mjcf_sha256=sha256(MJCF), seed=seed,
                        motion_format=motion_format, package=package.name, sdk=(SDK / "VERSION").read_text().strip(),
                        pad_columns=["frames", "lx", "ly", "rx"], num_clips=clips,
                        total_frames=frames*clips, hours=frames*clips/FPS/3600,
                        bytes=sum(c["bytes"] for c in records), clips=records)
        if windows:
            manifest["mm_precision"] = mm_precision
        atomic_json(stage / "index.json", manifest)
        stage.rename(output)
    print(f"{clips} clips, {clips*frames} frames at {FPS:g} Hz -> {output / 'clips'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clips", type=int, default=10)
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--mm-precision", choices=MM_VERSIONS, default="mixed")
    parser.add_argument("--motion-format", choices=FORMATS, default="ordinary")
    parser.add_argument("--seed", type=int, default=42)
    packages = SDK / "runtime_packages"
    parser.add_argument("--package", choices=sorted(p.name for p in packages.glob("mmrp-*")),
                        default="mmrp-647c298a051715df")
    args = parser.parse_args()
    if args.clips < 1 or not math.isfinite(args.seconds) or args.seconds < 1 or args.seed < 0:
        parser.error("Require clips >= 1, seconds >= 1 and seed >= 0")
    generate(args.out.absolute(), packages / args.package, args.clips, round(args.seconds * FPS), args.seed, args.motion_format, args.mm_precision)
