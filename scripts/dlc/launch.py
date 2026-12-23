"""Validate the snapshot, configure GPU caches and run training in the same interpreter."""
import hashlib
import re
import runpy
import tempfile
import time
import json
import os
import sys
from pathlib import Path

START = time.monotonic()

import numpy as np
import torch

def kernel_paths(runtime, env_key, gpu, capability, torch_version, cuda):
    model = re.sub(r"[^A-Za-z0-9_.-]", "_", gpu)
    arch = f"{model}-sm{capability[0]}{capability[1]}"
    directory = Path(runtime)/"kernels"/arch/f"torch{torch_version}-cuda{cuda}-{env_key}"
    return {key: str(directory/name) for key, name in (
        ("TORCHINDUCTOR_CACHE_DIR", "torchinductor"), ("TRITON_CACHE_DIR", "torchinductor/triton/0"),
        ("WARP_CACHE_PATH", "warp"), ("CUDA_CACHE_PATH", "cuda"), ("TORCH_EXTENSIONS_DIR", "extensions"))}


def isolate_builds(paths, directory):
    # Inductor publishes these graph entries with write_atomic; generated C++,
    # Triton unpacking, extension locks and scratch files must stay process-local.
    shared = Path(paths["TORCHINDUCTOR_CACHE_DIR"])
    local = Path(directory)/"torchinductor"
    local.mkdir(parents=True)
    for name in ("fxgraph", "aotautograd"):
        target = shared/name
        target.mkdir(parents=True, exist_ok=True)
        (local/name).symlink_to(target.resolve(), target_is_directory=True)
    return {**paths, "TORCHINDUCTOR_CACHE_DIR": str(local),
            "TRITON_CACHE_DIR": str(local/"triton/0"),
            "TORCH_EXTENSIONS_DIR": str(local/"extensions")}


def check_acp_xy(motion, index, argv):
    return check_acp_library(motion, index, argv, xy=True)


def check_acp_library(motion, index, argv, *, xy):
    """Check a complete, immutable ACP task library before model allocation."""
    import argparse
    from collections import Counter
    from io import BytesIO
    from partymimic.acp import chair
    from partymimic.acp.commands import flat_labels

    visual_xy = "--depth_goal_xy" in argv
    if visual_xy:
        assert xy and {"--terrain", "--depth", "--depth_cnn", "--depth_flat_only", "--depth_zero_terrain"} <= set(argv)
        assert index.get("stage1_subset") == "flat_only" and "--acp" not in argv
    else:
        assert "--acp" in argv and "--terrain" in argv and not {"--velocity", "--depth"} & set(argv)
    assert index["position_unit"] == "meters" and index["fps"] == 50
    if xy:
        assert index["group"] == "acp_goal_xy" and "velocity_command" not in index
    else:
        assert index["group"] == "acp_velocity_updown"
        assert {"--terrain_flat_split", "--acp_episode_csi"} <= set(argv)
        assert not {"--acp_stage", "--acp_dagger", "--acp_terrain_goal"} & set(argv)
        assert not any(arg == "goal_xy" or arg.endswith("=goal_xy") for arg in argv)
        meta = index["velocity_command"]
        assert meta["axes"] == ["vx_m_s", "vy_m_s", "wz_rad_s"] and meta["frame"] == "root_yaw"
        assert meta["source"] == "L_velocity_plus_down_and_turn"
        assert index["coverage"] == dict(flat=640, box58=152, stairs_up=1203, stairs_down=1036, sit=1)
        for audit_key in ("audit", "ascent_audit"):
            data = (motion.parent / f"{audit_key}.json").read_bytes()
            assert hashlib.sha256(data).hexdigest() == index[audit_key + "_sha256"]
            if audit_key == "audit":
                box_audit = json.loads(data)["details"]
    raw = (motion / "terrain.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == index["terrain_sha256"]
    geometry = json.loads(raw)
    counts = Counter()
    frames = valid = 0
    for row in index["clips"]:
        name = Path(row["file"]).stem
        boxes = geometry[name]
        kind = row["category"]
        n = row["frames"]
        counts[kind] += 1
        frames += n
        data = (motion.parent / row["file"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == row["sha256"], name
        with np.load(BytesIO(data), allow_pickle=False) as z:
            assert n > 33 and z["fps"].item() == 50 and z["joint_names"].tolist() == index["joint_names"]
            assert not {"goal_speed", "goal_yaw"} & set(z.files)
            if xy:
                assert "velocity_command" not in z
            else:
                assert not any(k.startswith("goal") for k in z.files)
                cmd = z["velocity_command"]
                assert cmd.shape == (n, 3) and cmd.dtype == np.float32 and np.isfinite(cmd).all()
                # V6's nominal limits were set by the flat generator. The MM approach
                # and departure of a box clip can turn at up to pi/2 rad/s.
                bounds = np.asarray(meta["limits"], dtype=float)
                if kind == "box58":
                    bounds[2] = (-np.pi / 2, np.pi / 2)
                    audit_row = box_audit[name]
                    start, stop = audit_row["entry"], audit_row["exit"]
                    assert 0 < start < stop < n and audit_row["speed"] > 0 and not cmd[:, 1].any()
                    assert (cmd[start:stop] == [audit_row["speed"], 0, 0]).all()
                    assert audit_row["box_min"] >= -.01 and audit_row["floor_min"] >= -.015
                    assert audit_row["top_frames"] >= 8 and audit_row["hand_frames"] >= 8
                assert ((cmd >= bounds[:, 0] - 1e-5) & (cmd <= bounds[:, 1] + 1e-5)).all(), name
                assert row["command_source"] == {
                    "flat": "mmr_control.cmd", "box58": "blind_mm_hold", "stairs_up": "stair_progress_1s",
                    "stairs_down": "descent_progress_1s", "sit": "quick_turn_sdk_then_stop",
                }[kind]
                if kind in ("stairs_up", "stairs_down"):
                    assert (cmd[:, 0] >= 0).all() and not cmd[:, 1:].any(), name
            for key, shape in (("joint_pos", (n, 27)), ("body_pos_w", (n, 1, 3)), ("body_quat_w", (n, 1, 4))):
                a = z[key]
                assert a.shape == shape and np.isfinite(a).all(), (name, key)
            assert np.allclose(np.linalg.norm(a, axis=-1), 1., atol=1e-5)
            if kind == "flat":
                assert not boxes
                if xy:
                    flat_labels(z, n, name)
                    valid += int(z["goal_valid"].sum())
                else:
                    assert name.startswith("mm__velocity_") and row["sha256"] == row["source_sha256"]
                    valid += n
            else:
                assert boxes and "goal_xy" not in z
                if kind == "box58":
                    assert len(boxes) == 1 and np.allclose(boxes[0][2:6], [.29, .8, .4575, .29])
                elif kind == "sit":
                    assert chair.VERSIONS[name] == index.get("chair_reference", "stationary")
                    assert row["sha256" if xy else "source_sha256"] == chair.SHA256[name] and len(boxes) == 6
                    if not xy:
                        assert name == chair.TURN and np.array_equal(cmd, chair.builtin_velocity(name, n))
                        with np.load(chair.builtin()[0] / f"{name}.npz", allow_pickle=False) as original:
                            assert all(np.array_equal(z[key], original[key]) for key in original.files)
                    assert np.allclose(boxes, chair.BOXES, rtol=0, atol=1e-8)
                    contact = z["source_seat_contact"]
                    first = chair.CONTACT_START if name == chair.TURN else 78
                    assert contact.dtype == np.bool_ and np.array_equal(contact, np.arange(n) >= first)
                else:
                    assert kind in ("stairs_up", "stairs_down") and 5 <= len(boxes) <= 7
                    assert np.all(np.diff([b[2]+b[5] for b in boxes]) > .01)
                    if kind == "stairs_down":
                        root = z["body_pos_w"][:, 0]
                        assert name.startswith("stairs_down__") and root[0, 2] - root[-1, 2] > .4
                        assert np.allclose(root[[0, -1], 2], [.82 + boxes[-1][2] + boxes[-1][5], .82], atol=.16)
    obstacle_only = "--acp_obstacle_only" in argv
    assert (obstacle_only or valid > 0) and frames == index["total_frames"] and counts == index["coverage"]
    subset = index.get("stage1_subset")
    if obstacle_only:
        assert xy and not subset and counts == dict(box58=152, stairs_up=1203, stairs_down=1036, sit=1)
    elif subset is None:
        assert set(counts) - {"stairs_down"} == {"flat", "box58", "stairs_up", "sit"} and counts["sit"] == 1
    else:
        assert xy and "--acp_stage" not in argv and (visual_xy or "--acp_svm_goal" in argv)
        if subset == "flat_only":
            assert (visual_xy or "--acp_flat_no_contact" in argv) and not {"--terrain_flat_split", "--acp_episode_csi"} & set(argv)
        else:
            assert "--acp_episode_csi" in argv
        assert index["source_indices"] == ["f7cc607246ef60cc016f60336c591746dd67ce93d8f48f675f67d7170c1be906"]
        assert counts == {"no_box": dict(flat=600, stairs_up=1203, stairs_down=1036, sit=1),
                          "flat_sit": dict(flat=600, sit=1), "flat_only": dict(flat=600)}[subset]
        assert set(geometry) == {Path(row["file"]).stem for row in index["clips"]}
    if "stairs_down" in counts:
        audit = (motion.parent / "descent_audit.json").read_bytes()
        assert hashlib.sha256(audit).hexdigest() == index["descent_audit_sha256"]
        assert json.loads(audit)["checks"]["pass"] == counts["stairs_down"]
    if not xy:
        return dict(group=index["group"], coverage=dict(counts), total_frames=frames, flat_frames=valid,
                    velocity_command=meta, chair_reference=index["chair_reference"], acp_stage=1)
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--acp_terrain_goal", choices=("lookahead", "final"), default="lookahead")
    parser.add_argument("--acp_stage1_subset", choices=("no_box", "flat_sit", "flat_only"))
    parser.add_argument("--acp_latent_dim", type=int, choices=(32, 64, 128), default=32)
    parser.add_argument("--acp_goal_progress_weight", type=float, default=0.)
    parser.add_argument("--acp_flat_teacher_weight", type=float, default=0.)
    parser.add_argument("--acp_forward_view", action="store_true")
    parser.add_argument("--acp_stage3_early_parent", type=int)
    parser.add_argument("--acp_flat_reference_reward", action="store_true")
    parser.add_argument("--acp_h_study", choices=tuple(f"H{i}" for i in range(1,8)))
    options, _ = parser.parse_known_args(argv[1:])
    assert visual_xy or options.acp_stage1_subset == subset, "Wrong Stage 1 training subset"
    info = dict(group=index["group"], coverage=dict(counts), total_frames=frames, flat_active_frames=valid,
                chair_reference=None if subset == "flat_only" else index.get("chair_reference", "stationary"), acp_terrain_goal=options.acp_terrain_goal)
    if "--acp_v5" in argv:
        info.update(acp_latent_dim=options.acp_latent_dim)
    if subset:
        info.update(stage1_subset=subset)
    if "--acp_stage" in argv:
        stage = int(argv[argv.index("--acp_stage")+1])
        parent = Path(argv[argv.index("--init")+1])
        digest = hashlib.sha256(parent.read_bytes()).hexdigest()
        assert digest == os.environ["ACP_INIT_SHA256"]
        ck = torch.load(parent, map_location="cpu", weights_only=True)
        assert ck["args"].get("acp_command") == "goal_xy" and ck["args"].get("acp_stage", 1) == stage-1
        assert ck["args"].get("acp_terrain_goal", "lookahead") == options.acp_terrain_goal, "Wrong terrain goal parent"
        assert ck["args"].get("acp_latent_dim", 32) == options.acp_latent_dim, "Wrong latent width parent"
        if options.acp_h_study:
            name = options.acp_h_study
            cfg = json.loads((Path(__file__).resolve().parents[2] / "configs/acp/goal_xy_stage2_h.json").read_text())
            exp = cfg["groups"][name]
            library = cfg["libraries"][exp["library"]]
            assert stage == 2 and options.acp_latent_dim == 32 and options.acp_terrain_goal == "final"
            assert digest == cfg["parent"]["sha256"] and ck["iteration"] == cfg["parent"]["iteration"]
            assert ck["args"].get("acp_hybrid_reward") and ck["args"].get("acp_svm_goal")
            assert index["coverage"] == library["coverage"] and frames == library["frames"]
            assert hashlib.sha256((motion.parent/"index.json").read_bytes()).hexdigest() == library["index_sha256"]
            assert not (options.acp_flat_reference_reward or options.acp_goal_progress_weight
                        or options.acp_forward_view or options.acp_flat_teacher_weight)
            if exp["library"] == "starts":
                assert index["h_base_sha256"] == cfg["libraries"]["full"]["index_sha256"]
                raw = (motion.parent/"h_windows.json").read_bytes()
                assert hashlib.sha256(raw).hexdigest() == index["h_bank_sha256"] == library["bank_sha256"]
                bank = json.loads(raw)
                assert len(bank["start"]) == len(bank["turn"]) == 256
                assert {r["name"] for k in ("start", "turn") for r in bank[k]} == {
                    k for k in geometry if k.startswith("zz_h_")}
                info.update(h_bank_sha256=index["h_bank_sha256"], h_start_clips=512)
            info.update(acp_h_study=name)
        if stage == 2:
            assert ck["iteration"] == ck["args"]["iterations"] == 16000, "Incomplete Stage 1"
            info.update(acp_goal_progress_weight=options.acp_goal_progress_weight)
            if options.acp_flat_teacher_weight:
                info.update(acp_flat_teacher_weight=options.acp_flat_teacher_weight)
            if options.acp_flat_reference_reward:
                info.update(acp_flat_reference_reward=True)
        elif stage == 3 and ("--acp_latent_dim" in argv or options.acp_stage3_early_parent is not None):
            from partymimic.acp.options import validate_stage3_handover
            assert ck["args"].get("acp_forward_view", False) == options.acp_forward_view
            early = options.acp_stage3_early_parent
            if early is None:
                assert ck["iteration"] == ck["args"]["iterations"] == 10000
            state = validate_stage3_handover(ck, early)
            if early is not None:
                info.update(acp_stage3_early_parent=early, parent_eta_obs=state["eta_obs"],
                            parent_eta_rew=state["eta_rew"], parent_planner_updates=state["updates"])
        if options.acp_forward_view:
            info.update(acp_forward_view=True)
        info.update(init=str(parent), init_sha256=digest, parent_iteration=ck["iteration"], acp_stage=stage)
    return info


def main(work):
    assert torch.cuda.is_available(), "CUDA is unavailable in this DLC container"
    paths = kernel_paths(os.environ["PM_RUNTIME"], os.environ["PM_ENV_KEY"],
                         torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0),
                         torch.__version__, torch.version.cuda)
    graph_store = paths["TORCHINDUCTOR_CACHE_DIR"]
    paths = isolate_builds(paths, work)
    print("Shared FX/AOT graph store:", graph_store, flush=True)
    for path in paths.values():
        Path(path).mkdir(parents=True, exist_ok=True)
    os.environ.update(paths)
    print("Compiler caches:", paths, flush=True)
    import mujoco
    from partymimic.robot import get_robot

    motion = Path(os.environ["MOTION_DIR"])
    index_path = motion.parent / "index.json"
    index = json.loads(index_path.read_text())
    robot = get_robot("t3_27dof")
    assert index["complete"] and index["robot"] == robot.name, "Incomplete or wrong dataset"
    assert index["joint_names"] == list(robot.joint_names), "Dataset joint order mismatch"
    clips = sorted(motion.glob("*.npz"))
    assert len(clips) == index["num_clips"] > 0, "Clip count mismatch"
    expected = {row["file"] for row in index["clips"]}
    assert expected == {str(p.relative_to(motion.parent)) for p in clips}, "Clip list mismatch"
    index_sha256 = hashlib.sha256(index_path.read_bytes()).hexdigest()
    if os.environ.get("MOTION_INDEX_SHA256"):
        assert index_sha256 == os.environ["MOTION_INDEX_SHA256"], "Dataset manifest changed"
    terrain_info = {}
    xy_goal = "--depth_goal_xy" in sys.argv or "--acp_command=goal_xy" in sys.argv or (
        "--acp_command" in sys.argv and sys.argv[sys.argv.index("--acp_command")+1] == "goal_xy")
    if xy_goal:
        terrain_info.update(check_acp_xy(motion, index, sys.argv))
    elif index.get("group") == "acp_velocity_updown":
        terrain_info.update(check_acp_library(motion, index, sys.argv, xy=False))
    elif "--velocity" in sys.argv[1:] or "--depth" in sys.argv[1:] or "--acp" in sys.argv[1:]:
        meta = index["velocity_command"]
        assert meta["axes"] == ["vx_m_s", "vy_m_s", "wz_rad_s"] and meta["frame"] == "root_yaw"
        expected_source = "mmr_control.cmd"
        if "--depth" in sys.argv or "--acp" in sys.argv:
            group = index["group"]
            if "--acp" in sys.argv:
                assert group in ("A", "box58_mm", "box58_stairs", "box58_sit", "box58_stairs_sit") and "--depth" not in sys.argv
                if group == "A":
                    assert index["coverage"]["stairs_up"] == 1203
                    assert index["coverage"]["flat_clips"] == 640
                    assert "--acp_paper_reward" in sys.argv and "--acp_surface_support" in sys.argv
                assert "--terrain_flat_split" in sys.argv and "--terrain" in sys.argv
                stage = int(sys.argv[sys.argv.index("--acp_stage")+1]) if "--acp_stage" in sys.argv else 1
                if stage in (2, 3):
                    assert "--init" in sys.argv and (group == "box58_stairs" or (stage == 2 and group == "box58_stairs_sit"))
                    parent = Path(sys.argv[sys.argv.index("--init")+1])
                    digest = hashlib.sha256(parent.read_bytes()).hexdigest()
                    assert digest == os.environ["ACP_INIT_SHA256"], "Parent weights changed"
                    terrain_info.update(init=str(parent), init_sha256=digest)
                terrain_info.update(acp_stage=stage)
            assert ("--passive_door" in sys.argv) == (group == "door_mm")
            if group == "door_mm":
                from partymimic.door import CLOSED
                expected_source = "flat_mm_and_blind_mm_hold"
                assert index["motion_format"] == "ordinary" and index["fps"] == 50
                assert all(flag in sys.argv for flag in ("--terrain", "--terrain_flat_split", "--depth_cnn"))
                assert not any(flag in sys.argv for flag in ("--depth_terrain_cmd","--depth_flat_only","--depth_zero_terrain"))
                raw = (motion.parent/"audit.json").read_bytes()
                assert hashlib.sha256(raw).hexdigest() == index["audit_sha256"]
                audit = json.loads(raw)
                assert audit["passed"] == len(audit["details"]) == index["coverage"]["door"] > 0
                assert audit["passed"] + sum(audit["rejected"].values()) == audit["candidates"]
                assert index["num_clips"] - audit["passed"] == index["coverage"]["flat_clips"] == 640
                terrain_info.update(group=group,door_clips=audit["passed"],source_motion=audit["source_motion"],
                                    audit_sha256=index["audit_sha256"])
            elif group in ("box58_mm", "box58_stairs", "box58_sit", "box58_stairs_sit"):
                mixed = group in ("box58_stairs", "box58_stairs_sit")
                expected_source = "flat_mm_box_hold_stair_progress" if mixed else "flat_mm_and_blind_mm_hold"
                assert index["motion_format"] == "ordinary" and index["fps"] == 50
                assert "--depth_terrain_cmd" not in sys.argv and "--depth_flat_only" not in sys.argv
                raw = (motion.parent / "audit.json").read_bytes()
                assert hashlib.sha256(raw).hexdigest() == index["audit_sha256"]
                audit = json.loads(raw)
                assert audit["passed"] == len(audit["details"]) == index["coverage"]["box58"] > 0
                assert audit["passed"] + sum(audit["rejected"].values()) == audit["candidates"]
                multi = 0
                if mixed:
                    assert (("--acp" in sys.argv and ("--acp_episode_csi" in sys.argv or stage in (2, 3))) or
                            ("--stair_split" in sys.argv and "--depth_cnn" in sys.argv))
                    raw = (motion.parent / "ascent_audit.json").read_bytes()
                    assert hashlib.sha256(raw).hexdigest() == index["ascent_audit_sha256"]
                    ascent = json.loads(raw)
                    assert ascent["pairing_sha256"] == index["pairing_sha256"]
                    multi = ascent["stairs_up"]
                    assert multi == index["coverage"]["stairs_up"] == 1203
                    assert ascent["flat_clips"] == 640 and audit["passed"] == 152
                    terrain_info.update(stair_clips=multi, box58_clips=audit["passed"])
                if group in ("box58_sit", "box58_stairs_sit"):
                    assert "--acp" in sys.argv
                    if stage == 2:
                        assert mixed and "--acp_stage2_variant" in sys.argv
                        assert sys.argv[sys.argv.index("--acp_stage2_variant")+1] == "l_body"
                    else:
                        assert stage == 1 and "--acp_episode_csi" in sys.argv
                        assert all(k in sys.argv for k in ("--acp_dual_encoder", "--acp_svm_goal", "--acp_hybrid_reward"))
                    expected_source = "flat_mm_box_hold_stationary_sit"
                    coverage = {"flat_clips": 640, "box58": 152, "sit": 1}
                    if mixed:
                        expected_source = "flat_mm_box_hold_stair_progress_stationary_sit"
                        coverage["stairs_up"] = 1203
                    assert index["coverage"] == coverage
                    raw = (motion.parent / "sit_audit.json").read_bytes()
                    assert hashlib.sha256(raw).hexdigest() == index["sit_audit_sha256"]
                    sit = json.loads(raw)
                    assert [sit["base_index_sha256"]] == index["source_indices"]
                    assert sit["frames"] == 111 and len(sit["boxes"]) == 6
                    assert min(sit["min_floor_gap_m"], sit["min_chair_gap_m"]) >= -.001
                    assert sit["max_seated_gap_m"] < .006 and sit["final_seated_gap_m"] < .001
                    assert abs(sit["label_contact_start"] - sit["source_contact_start"]) <= 2
                    assert sit["label_report"]["support_frames"]["pelvis"] >= 30
                    multi += 1
                    terrain_info.update(sit_clips=1, box58_clips=audit["passed"], sit_audit_sha256=index["sit_audit_sha256"])
                assert index["num_clips"] - audit["passed"] - multi == index["coverage"]["flat_clips"] == 640
                terrain_info.update(group=group, audit_sha256=index["audit_sha256"])
            elif group == "box58":
                expected_source = "flat_mm_and_box_intent"
                assert index["motion_format"] == "ordinary" and index["fps"] == 50
                assert index["coverage"] == {"flat_clips": 640, "box58": 6}
                assert index["num_clips"] == 646 and "--depth_terrain_cmd" not in sys.argv
                terrain_info.update(group=group, archive_sha256=index["archive_sha256"])
            else:
                expected_source = {"A": "flat_mm_and_stair_progress", "B": "flat_mm_and_f11"}[group]
                assert index["motion_format"] == "ordinary" and index["pairing_sha256"]
                raw = (motion.parent.parent / "audit.json").read_bytes()
                assert hashlib.sha256(raw).hexdigest() == index["ascent_audit_sha256"], "Missing or changed FK audit"
                audit = json.loads(raw)
                assert audit["pairing_sha256"] == index["pairing_sha256"]
                assert audit["stairs_up"] == index["coverage"]["stairs_up"] > 0
                assert audit["flat_clips"] == index["coverage"]["flat_clips"] > 0
                resolution = sys.argv[sys.argv.index("--depth_resolution") + 1] if "--depth_resolution" in sys.argv else "32x18"
                if "--acp" in sys.argv:
                    resolution = None
                terrain_info.update(group=group, depth_resolution=resolution, pairing_sha256=index["pairing_sha256"],
                                    ascent_audit_sha256=index["ascent_audit_sha256"])
        assert meta["source"] == expected_source and meta["mode"] == 0
        for row in index["clips"]:
            payload = (motion.parent/row["file"]).read_bytes()
            assert hashlib.sha256(payload).hexdigest() == row["sha256"], row["file"]
            if "--depth" in sys.argv or "--acp" in sys.argv:
                import io
                with np.load(io.BytesIO(payload), allow_pickle=False) as clip:
                    assert "mm_future" not in clip and "mm_version" not in clip
                    assert "motion_format" not in clip or clip["motion_format"].item() == "ordinary"
                    command = clip["velocity_command"]
                    assert command.shape == (row["frames"], 3) and np.isfinite(command).all()
                    if row["command_source"] == "mmr_control.cmd":
                        assert row["sha256"] == row["source_sha256"]
                    elif group == "door_mm":
                        info = audit["details"][Path(row["file"]).stem]
                        start, stop = info["entry"], info["exit"]
                        assert row["category"] == "door" and row["command_source"] == "blind_mm_hold"
                        assert 0 < start < stop < len(command) and command.dtype == np.float32
                        assert (command[start:stop] == [info["speed"], 0, 0]).all() and info["speed"] > 0
                        assert info["floor_min"] >= -.015 and info["bar_min"] >= -.01 and info["panel_min"] >= -.001
                        assert info["hand_frames"] >= 12 and info["join_rad"] <= .16
                        h = clip["door_state"]
                        assert h.shape == (len(command),2) and np.isfinite(h).all()
                        assert (h[:start] == 0).all() and 1.4 < h[start:stop,0].max() < 1.71
                        assert clip["door_bar_contact"][start:stop].sum() >= info["hand_frames"]
                        assert all(np.isfinite(clip[k]).all() for k in ("joint_pos","body_pos_w","body_quat_w"))
                    elif group in ("box58_sit", "box58_stairs_sit") and row.get("category") == "sit":
                        assert row["sha256"] == sit["chair_clip_sha256"] and row["source_sha256"] == sit["source_sha256"]
                        assert row["command_source"] == "stationary_sit" and row["frames"] == sit["frames"]
                        assert not command.any() and command.dtype == np.float32
                        assert clip["joint_names"].tolist() == index["joint_names"] and clip["fps"].item() == 50
                        assert np.array_equal(clip["source_seat_contact"], np.arange(len(command)) >= sit["source_contact_start"])
                        for key, shape in (("joint_pos", (27,)), ("body_pos_w", (1, 3)), ("body_quat_w", (1, 4))):
                            assert clip[key].shape == (len(command), *shape) and np.isfinite(clip[key]).all()
                        assert np.allclose(np.linalg.norm(clip["body_quat_w"], axis=-1), 1, atol=1e-5)
                    elif group in ("box58_mm", "box58_stairs", "box58_sit", "box58_stairs_sit") and row["command_source"] == "blind_mm_hold":
                        info = audit["details"][Path(row["file"]).stem]
                        start, stop = info["entry"], info["exit"]
                        assert 0 < start < stop < len(command)
                        assert (command[start:stop] == [info["speed"], 0, 0]).all()
                        assert info["speed"] > 0 and info["box_min"] >= -.01 and info["floor_min"] >= -.015
                        assert info["top_frames"] >= 8 and info["hand_frames"] >= 8
                        assert command.dtype == np.float32 and not command[:, 1].any()
                        assert np.isfinite(clip["joint_pos"]).all() and clip["joint_pos"].shape == (len(command), 27)
                        assert np.isfinite(clip["body_pos_w"]).all() and clip["body_pos_w"].shape == (len(command), 1, 3)
                        assert np.allclose(np.linalg.norm(clip["body_quat_w"], axis=-1), 1, atol=1e-5)
                    else:
                        assert (command[:, 0] >= 0).all() and not command[:, 1:].any()
        terrain_info.update(velocity_command=meta, total_frames=index["total_frames"])
    if "--terrain" in sys.argv[1:]:
        # Explicit terrain must exist before train.py; otherwise it would infer terrain
        # and could move clips out of a shared, reusable dataset.
        terrain_path = motion / "terrain.json"
        assert terrain_path.is_file(), "Explicit terrain.json is required for DLC --terrain"
        terrain_sha256 = hashlib.sha256(terrain_path.read_bytes()).hexdigest()
        assert terrain_sha256 == index["terrain_sha256"], "Terrain checksum mismatch"
        boxes = json.loads(terrain_path.read_text())
        assert set(boxes) == {p.stem for p in clips}, "Terrain/clip name mismatch"
        if not xy_goal and index.get("group") != "acp_velocity_updown" and ("--depth" in sys.argv or "--acp" in sys.argv):
            if group == "door_mm":
                assert {k for k,v in boxes.items() if v} == set(audit["details"])
            if group in ("box58_mm", "box58_stairs", "box58_sit", "box58_stairs_sit"):
                assert {k for k,v in boxes.items() if len(v) == 1} == set(audit["details"])
                assert sum(len(v) > 1 for v in boxes.values()) == multi
            if group == "box58":
                assert sum(map(bool, boxes.values())) == 6
            for row in index["clips"]:
                uphill = bool(boxes[Path(row["file"]).stem])
                if group == "door_mm":
                    assert boxes[Path(row["file"]).stem] == (CLOSED if uphill else [])
                    assert row["command_source"] == ("blind_mm_hold" if uphill else "mmr_control.cmd")
                    continue
                if group in ("box58_mm", "box58_stairs", "box58_sit", "box58_stairs_sit"):
                    geometry = boxes[Path(row["file"]).stem]
                    if group in ("box58_sit", "box58_stairs_sit") and row.get("category") == "sit":
                        assert row["file"] == "clips/sit_chair.npz" and row["category"] == "sit"
                        assert row["command_source"] == "stationary_sit" and geometry == sit["boxes"]
                        assert np.isclose(geometry[0][2] + geometry[0][5], .382)
                        continue
                    if len(geometry) > 1:
                        assert group in ("box58_stairs", "box58_stairs_sit") and 5 <= len(geometry) <= 7
                        assert row["category"] == "stairs_up" and row["command_source"] == "stair_progress_1s"
                        continue
                    assert row["command_source"] == ("blind_mm_hold" if uphill else "mmr_control.cmd")
                    if uphill:
                        geometry = boxes[Path(row["file"]).stem]
                        assert len(geometry) == 1 and np.allclose(geometry[0][2:6], [.29, .8, .4575, .29])
                        assert row["category"] == "box58"
                    continue
                if group == "box58":
                    assert row["command_source"] == ("box_forward_intent" if uphill else "mmr_control.cmd")
                    if uphill:
                        assert row["category"] == "box58"
                        geometry = boxes[Path(row["file"]).stem]
                        assert len(geometry) == 1 and np.allclose(geometry[0][2:], [.29, .8, .4575, .29, 0])
                    continue
                source = "stair_progress_1s" if group == "A" else "mmr_input_step"
                assert row["command_source"] == (source if uphill else "mmr_control.cmd")
                assert not uphill or row["category"] == "stairs_up"
                if "--acp" in sys.argv and uphill:
                    stairs = boxes[Path(row["file"]).stem]
                    assert 5 <= len(stairs) <= 7 and row["frames"] > 33
                    assert np.all(np.diff([b[2]+b[5] for b in stairs]) > .01)
                if "--acp" in sys.argv and not uphill:
                    assert Path(row["file"]).stem.startswith("mm__velocity_")
        for name, row in boxes.items():
            b = np.asarray(row, dtype=float).reshape(-1, 7)
            assert len(b) <= 16 and np.isfinite(b).all(), f"Invalid terrain: {name}"
            assert (b[:, 3:6] > 0).all(), f"Nonpositive terrain size: {name}"
        assert not any(row.get("quality_status") == "error" or row.get("source_quality_status") == "error"
                       for row in index["clips"]), "Error motion in terrain dataset"
        terrain_info.update(terrain=True, terrain_sha256=terrain_sha256,
                            terrain_clips=sum(bool(row) for row in boxes.values()))
    if "--soma_dir" in sys.argv:
        soma = Path(sys.argv[sys.argv.index("--soma_dir") + 1])
        raw = (soma.parent / "index.json").read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        assert digest == os.environ["SOMA_INDEX_SHA256"], "SOMA manifest changed"
        si = json.loads(raw)
        assert si["complete"] and all(si[k] == index[k] for k in ("robot", "joint_names", "fps", "quaternion_order"))
        files = {str(p.relative_to(soma.parent)) for p in soma.glob("*.npz")}
        assert len(files) == si["num_clips"] > 0 and files == {row["file"] for row in si["clips"]}
        terrain_info.update(soma_dir=str(soma), soma_clips=len(files), soma_sha256=digest)
    with np.load(clips[0], allow_pickle=False) as clip:
        assert clip["joint_names"].tolist() == list(robot.joint_names)
        assert float(clip["fps"].item()) == 50.0
        q = clip["joint_pos"]
        assert q.ndim == 2 and q.shape[1] == 27 and q.shape[0] >= 2
        assert clip["body_pos_w"].shape == (len(q), 1, 3)
        assert clip["body_quat_w"].shape == (len(q), 1, 4)
        assert all(np.isfinite(clip[k]).all() for k in ("joint_pos", "body_pos_w", "body_quat_w"))
    assert torch.cuda.is_bf16_supported(), "Default training requires BF16 support"
    torch.ones(1, device="cuda").add_(1)
    torch.cuda.synchronize()
    info = dict(graph_store=graph_store, env_key=os.environ["PM_ENV_KEY"], caches=paths, robot=robot.name, motion_dir=str(motion), num_clips=len(clips),
                index_sha256=index_sha256,
                torch=torch.__version__, cuda=torch.version.cuda, mujoco=mujoco.__version__,
                gpu=torch.cuda.get_device_name(0), gpu_count=torch.cuda.device_count(), **terrain_info)
    (Path(os.environ["RUN_DIR"]) / "preflight.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2), flush=True)
    print(f"Preflight complete after {time.monotonic()-START:.1f}s", flush=True)
    runpy.run_module("partymimic.train", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="pm-build-", dir="/tmp", ignore_cleanup_errors=True) as directory:
        main(directory)
