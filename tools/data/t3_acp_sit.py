"""Build an ACP Stage 1 L dataset with the original flat and vault clips plus one physical chair."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import mujoco as mj
import numpy as np
import torch

from partymimic.acp.labels import Labels
from partymimic.kinematics import Kinematics
from partymimic.motion import MotionLib
from partymimic.robot import get_robot
from partymimic.rotations import quat_slerp

BASE_SHA = "6746a9bef4c9403bc3b2bef0d0f883520426b9d03dbdc4aa1b62db455fc5b375"
CHAIR = "sit_chair"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def convert(src, dest, robot):
    with np.load(src, allow_pickle=False) as data:
        assert data["robot_name"].item() == "t3_27" and data["ground_z"].item() == 0.
        names = data["actuated_joint_names"].tolist()
        assert names == data["joint_names"][1:].tolist() == list(robot.joint_names)
        q = data["qpos"]
        fps = int(data["fps"].item())
        assert fps == 60 and q.shape == (133, 34) and np.isfinite(q).all()
        assert np.allclose(np.linalg.norm(q[:, 3:7], axis=1), 1., atol=1e-6)
        geometry = data["chair_boxes"]
        centers, halves = (geometry[:, :3]+geometry[:, 3:])/2, (geometry[:, 3:]-geometry[:, :3])/2
        assert geometry.shape == (6, 6) and np.all(halves > 0)
        np.testing.assert_allclose(centers, data["box_centers"])
        np.testing.assert_allclose(halves * 2, data["box_sizes"])
        np.testing.assert_allclose(data["terrain_boxes"][:6].min(1), geometry[:, :3])
        np.testing.assert_allclose(data["terrain_boxes"][:6].max(1), geometry[:, 3:])
        assert data["box_names"].tolist() == ["seat","rear_right","rear_left","front_right","front_left","backrest"]
        seat_height = float(data["seat_height"].item())
        assert abs(geometry[0, 5]-seat_height) < 1e-6
        contact = data["seat_contact"]
        assert contact.shape == (len(q),) and np.array_equal(contact, np.arange(len(q)) >= 93)
        assert np.abs(data["pelvis_gap_m"][contact]).max() < 1e-5
        # Use the original time domain, including both endpoints. The root quaternion is wxyz.
        t = np.arange((len(q)-1)*50//fps+1) * fps / 50
        i = np.minimum(t.astype(int), len(q)-2)
        w = t-i
        pose = (1-w[:, None])*q[i] + w[:, None]*q[i+1]
        pose[:, 3:7] = quat_slerp(*(torch.as_tensor(v, dtype=torch.float32)
                                    for v in (q[i, 3:7], q[i+1, 3:7], w))).numpy()
        pose = pose.astype(np.float32)
        assert np.isfinite(pose).all() and t[-1] == len(q)-1
        np.testing.assert_allclose(pose[::5], q[::6], atol=2e-6)
        seated = contact[np.floor(t).astype(int)]
        # The clip starts at the chair and only repositions the feet. Pelvis travel
        # while sitting is not a locomotion command. No terrain bit enters the policy.
        np.savez_compressed(dest, joint_pos=pose[:, 7:], body_pos_w=pose[:, None, :3],
                            body_quat_w=pose[:, None, 3:7], joint_names=names,
                            fps=np.array([50], np.float32), velocity_command=np.zeros((len(pose), 3), np.float32),
                            source_seat_contact=seated)
    return np.c_[centers, halves, np.zeros(len(centers))], pose, seated


def check(robot, folder, boxes, poses, seated):
    model_spec = mj.MjSpec.from_file(str(robot.mjcf_path))
    for i, box in enumerate(boxes):
        model_spec.worldbody.add_geom(name=f"chair_{i}", type=mj.mjtGeom.mjGEOM_BOX, pos=box[:3], size=box[3:6])
    model = model_spec.compile()
    assert [model.joint(i).name for i in range(1, model.njnt)] == list(robot.joint_names)
    assert np.all((poses[:, 7:] >= model.jnt_range[1:, 0]-1e-5) &
                  (poses[:, 7:] <= model.jnt_range[1:, 1]+1e-5))
    d = mj.MjData(model)
    chair = [model.geom(f"chair_{i}").id for i in range(6)]
    bodies = [g for g in range(model.ngeom) if model.geom(g).name.endswith("_collision")]
    assert all(model.geom_type[g] == mj.mjtGeom.mjGEOM_CAPSULE for g in bodies)
    gaps, floor = [], []
    for q in poses:
        d.qpos[:] = q
        mj.mj_forward(model, d)
        gaps.append([[mj.mj_geomDistance(model, d, g, b, .2, None) for b in chair] for g in bodies])
        floor.append(d.geom_xpos[bodies, 2]-model.geom_size[bodies, 0]
                     -model.geom_size[bodies, 1]*abs(d.geom_xmat[bodies, -1]))
    gaps = np.asarray(gaps)
    pelvis = gaps[:, bodies.index(model.geom("pelvis_collision").id), 0]
    assert gaps.min() >= -.001 and np.min(floor) >= -.001
    assert abs(pelvis[seated]).max() < .006 and abs(pelvis[-1]) < .001
    m = MotionLib([str(folder / (CHAIR+".npz"))], Kinematics(robot, "cpu"), "cpu", robot.load_motion)
    m.set_terrain(str(folder))
    m.load_velocity_commands(str(folder))
    labels = Labels(robot, m)
    first, last = labels.spans[0].tolist()
    source_first = int(np.argmax(seated))
    assert abs(first-source_first) <= 2 and last == len(poses)-1
    assert labels.active[first:, 8].all() and not labels.active[:first, 8].any()
    assert labels.active[:, :2].all() and not labels.active[:, 2:8].any()
    points = labels.xyz[first:, 8].numpy()
    assert np.all(np.abs(points[:, :2]-boxes[0, :2]) <= boxes[0, 3:5])
    assert np.allclose(points[:, 2], boxes[0, 2]+boxes[0, 5], atol=1e-5)
    assert (labels.face[first:, 8] == 0).all()
    assert (labels.next[first-75:first, 8] == first).all() and (labels.next[first:, 8] < 0).all()
    return dict(frames=len(poses), boxes=boxes.tolist(), min_chair_gap_m=float(gaps.min()),
                min_floor_gap_m=float(np.min(floor)), max_seated_gap_m=float(abs(pelvis[seated]).max()),
                final_seated_gap_m=float(pelvis[-1]), source_contact_start=source_first,
                label_contact_start=first, label_contact_end=last, label_report=labels.report)


def build(src, base, output, store=None):
    assert sha(base/"index.json") == BASE_SHA
    old = json.loads((base/"index.json").read_text())
    assert sha(base/"clips/terrain.json") == old["terrain_sha256"] and sha(base/"audit.json") == old["audit_sha256"]
    terrain = json.loads((base/"clips/terrain.json").read_text())
    robot = get_robot("t3_27dof")
    assert old["joint_names"] == list(robot.joint_names)
    assert old["mjcf_sha256"] == sha(Path(robot.mjcf_path))
    folder = output/"clips"
    folder.mkdir(parents=True, exist_ok=False)
    rows, geometry = [], {}
    for row in old["clips"]:
        if row.get("category") == "stairs_up":
            continue
        name = Path(row["file"]).stem
        assert row["file"] == f"clips/{name}.npz" and row["index"] == len(rows)
        assert len(terrain[name]) == (1 if row.get("category") == "box58" else 0)
        assert row["command_source"] == ("blind_mm_hold" if terrain[name] else "mmr_control.cmd")
        dst = output/row["file"]
        shutil.copyfile((store or (base/"clips"))/dst.name, dst)
        assert sha(dst) == row["sha256"]
        rows.append(row)
        geometry[name] = terrain[name]
    assert len(rows) == 792 and sum(bool(v) for v in geometry.values()) == 152
    shutil.copyfile(base/"audit.json", output/"audit.json")
    path = folder/(CHAIR+".npz")
    boxes, pose, seated = convert(src, path, robot)
    geometry[CHAIR] = boxes.tolist()
    dump(folder/"terrain.json", geometry)
    audit = check(robot, folder, boxes, pose, seated)
    audit.update(source=src.name, source_sha256=sha(src), source_frames=133, source_fps=60,
                 source_joint_order="T3_27", chair_clip_sha256=sha(path), base_index_sha256=BASE_SHA)
    dump(output/"sit_audit.json", audit)
    rows.append(dict(file=f"clips/{path.name}", index=len(rows), sha256=sha(path), frames=len(pose),
                     bytes=path.stat().st_size, category="sit", command_source="stationary_sit",
                     source_clip=src.name, source_sha256=sha(src)))
    index = {k:v for k,v in old.items() if k not in ("pairing_sha256", "ascent_audit_sha256")}
    n = sum(r["frames"] for r in rows)
    index.update(group="box58_sit", num_clips=len(rows), clips=rows, coverage=dict(flat_clips=640, box58=152, sit=1),
                 total_frames=n, hours=n/50/3600, bytes=sum(r["bytes"] for r in rows), source_indices=[BASE_SHA],
                 terrain_sha256=sha(folder/"terrain.json"), sit_audit_sha256=sha(output/"sit_audit.json"),
                 velocity_command=dict(old["velocity_command"], source="flat_mm_box_hold_stationary_sit"))
    dump(output/"index.json", index)
    print("Index", sha(output/"index.json"), "frames", n, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("base", type=Path, help="The L V6 dataset root")
    parser.add_argument("output", type=Path)
    parser.add_argument("--store", type=Path, help="Optional byte-identical local cache of V6 flat and box clips")
    args = parser.parse_args()
    build(args.scene, args.base, args.output, args.store)
