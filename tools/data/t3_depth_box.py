"""Build a standalone fixed-future flat + T3_climb_v4 dataset."""

import hashlib
import io
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(flat, archive, out):
    meta = json.loads((flat / "index.json").read_text())
    assert meta["fps"] == 50 and meta["motion_format"] == "ordinary"
    assert meta["velocity_command"]["source"] == "mmr_control.cmd"
    clips = out / "clips"
    clips.mkdir(parents=True)
    rows = meta["clips"]
    assert len(rows) == 640
    terrain = {}
    for row in rows:
        path = flat / row["file"]
        assert digest(path) == row["sha256"]
        shutil.copyfile(path, clips / path.name)
        row.update(command_source="mmr_control.cmd", source_sha256=row["sha256"])
        terrain[path.stem] = []

    with zipfile.ZipFile(archive) as z:
        for i in range(6):
            with np.load(io.BytesIO(z.read(f"t3_{i}.npz"))) as data:
                assert data["joint_names"].tolist() == meta["joint_names"]
                q = data["qpos"]
                center, size = data["box_center"], data["box_size"]
                assert np.allclose(size, [1.6, 0.915, 0.58])
                assert data["fps"].item() == 60 and np.isfinite(q).all()
            t = np.arange(len(q)) / 60
            u = np.arange(int(t[-1] * 50) + 1) / 50
            pose = np.column_stack([np.interp(u, t, col) for col in q.T]).astype("f")
            quat = Slerp(t, Rotation.from_quat(q[:, [4, 5, 6, 3]]))(u).as_quat()[
                :, [3, 0, 1, 2]
            ]
            quat[1:] *= np.cumprod(np.where((quat[1:] * quat[:-1]).sum(1) < 0, -1, 1))[
                :, None
            ]
            progress = (pose[:, 1] - center[1]) * (-1) ** i
            assert progress[0] < -size[1] / 2 and progress[-1] > size[1] / 2
            assert pose[np.abs(progress) < size[1] / 2, 2].max() > 1.3
            # Hold the approach intent even during hand support and landing.
            cmd = np.zeros((len(u), 3), "f")
            cmd[:, 0] = 0.4 * (1 + i // 2)
            path = clips / f"box58_v4_{i}.npz"
            np.savez(
                path,
                joint_pos=pose[:, 7:],
                body_pos_w=pose[:, None, :3],
                body_quat_w=quat[:, None].astype("f"),
                joint_names=meta["joint_names"],
                fps=np.array([50], "f"),
                velocity_command=cmd,
            )
            terrain[path.stem] = [list(center) + list(size / 2) + [0.0]]
            rows.append(
                {
                    "index": len(rows),
                    "file": f"clips/{path.name}",
                    "frames": len(u),
                    "bytes": path.stat().st_size,
                    "sha256": digest(path),
                    "category": "box58",
                    "command_source": "box_forward_intent",
                }
            )
    geom = clips / "terrain.json"
    geom.write_text(json.dumps(terrain, sort_keys=True))
    frames = sum(r["frames"] for r in rows)
    meta["velocity_command"].update(
        source="flat_mm_and_box_intent", box_vx=[0.4, 0.8, 1.2]
    )
    meta.update(
        group="box58",
        num_clips=len(rows),
        total_frames=frames,
        hours=frames / 180000,
        bytes=sum(r["bytes"] for r in rows),
        terrain_sha256=digest(geom),
        archive_sha256=digest(archive),
        coverage={"flat_clips": 640, "box58": 6},
    )
    (out / "index.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
    print(frames, digest(out / "index.json"))


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
