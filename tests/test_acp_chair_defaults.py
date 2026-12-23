"""The reviewed quick turn stays fixed for the five-terrain tracker and four-task planner."""

import hashlib
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from partymimic.acp import chair
from partymimic.acp.commands import load_xy
from partymimic.acp.labels import Labels
from partymimic.acp.post import PostTask
from partymimic.acp.stage1 import Stage1
from partymimic.kinematics import Kinematics
from partymimic.motion import MotionLib
from partymimic.robot import get_robot

ROOT = Path(__file__).resolve().parents[1]


class ChairReference(unittest.TestCase):
    def test_reviewed_pose_and_contact(self):
        root, boxes = chair.builtin()
        old, old_boxes = chair.builtin(chair.STATIONARY)
        self.assertEqual(old_boxes, boxes)
        path = root / f"{chair.TURN}.npz"
        with (
            np.load(path) as clip,
            np.load(old / f"{chair.STATIONARY}.npz") as original,
        ):
            self.assertFalse(
                {"velocity_command", "goal_xy", "goal_yaw"} & set(clip.files)
            )
            self.assertEqual(clip["joint_pos"].shape, (525, 27))
            self.assertEqual(clip["fps"].item(), 50)
            np.testing.assert_array_equal(
                clip["source_seat_contact"], np.arange(525) >= 392
            )
            for key in (
                "body_pos_w",
                "body_quat_w",
                "joint_pos",
                "source_seat_contact",
            ):
                np.testing.assert_array_equal(clip[key][314:425], original[key])
                np.testing.assert_array_equal(
                    clip[key][-100:], original[key][-1:].repeat(100, axis=0)
                )
            np.testing.assert_allclose(
                clip["body_pos_w"][0, 0, :2], chair.START_XY, atol=1e-6
            )
            dx, dy = np.subtract(boxes[0][:2], chair.START_XY)
            w, x, y, z = clip["body_quat_w"][0, 0]
            yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            self.assertAlmostEqual(yaw, np.arctan2(dy, dx), places=5)
        robot = get_robot("t3_27dof")
        m = MotionLib([str(path)], Kinematics(robot, "cpu"), "cpu", robot.load_motion)
        m.set_terrain(str(root))
        load_xy(m, root, 0, terrain_goal="final")
        self.assertFalse(hasattr(m, "velocity_command"))
        torch.testing.assert_close(
            m.goal_xy_w, m.root_p[-1, :2].expand(525, 2), atol=0, rtol=0
        )
        labels = Labels(robot, m)
        first, last = labels.spans[0].tolist()
        self.assertLessEqual(abs(first - chair.CONTACT_START), 2)
        self.assertEqual(last, 524)
        self.assertFalse(labels.active[:first, 8].any())
        self.assertTrue(labels.active[first:, 8].all())
        self.assertTrue((labels.next[first - 75 : first, 8] == first).all())
        self.assertFalse(labels.active[:, 2:8].any())
        np.testing.assert_allclose(labels.xyz[first:, 8, 2], 0.382, atol=1e-5)

    def test_both_stages_split_chair_and_stairs(self):
        boxes = torch.full((4, 16, 7), -10.0)
        boxes[1, 0] = 0.25
        boxes[2, :6] = 0.25
        boxes[3, :6] = torch.tensor(chair.BOXES)
        n = chair.FRAMES
        m = SimpleNamespace(
            names=["flat", "box", "stairs", chair.TURN],
            q=torch.zeros(1),
            terrain_boxes=boxes,
            clip_has_terrain=boxes[:, 0, 2] > -9,
            clip_len=torch.full((4,), n),
            clip_start=torch.arange(4) * n,
            clip_end=torch.arange(1, 5) * n - 1,
            frame_bin=torch.arange(4 * n),
        )
        ids = torch.arange(4096)
        with patch("partymimic.acp.labels.Labels") as mock:
            mock.return_value.spans = torch.stack((m.clip_start, m.clip_end), -1)
            stage1 = Stage1(None, SimpleNamespace(motion=m), 32, csi_envs=4096)
            stage2 = PostTask.__new__(PostTask)
            Stage1.__init__(stage2, None, SimpleNamespace(motion=m), 32, post_envs=4096)
            stage2.stage, stage2.dev = 2, "cpu"
            for task in (stage1, stage2):
                frames, _ = task.frames(ids, ids >= 2048)
                self.assertEqual(task.sit, (3,))
                self.assertEqual(task.stairs.tolist(), [2])
                self.assertEqual(
                    torch.bincount(frames // n).tolist(), [2048, 684, 684, 680]
                )
            m.names[2] = chair.STATIONARY
            with self.assertRaisesRegex(ValueError, "single chair"):
                Stage1(None, SimpleNamespace(motion=m), 32, csi_envs=4096)

    def test_default_and_archived_training_scripts(self):
        cfg = json.loads((ROOT / "configs/acp/goal_xy_defaults.json").read_text())
        self.assertEqual(cfg["chair_reference"], chair.DEFAULT)
        self.assertEqual(cfg["sha256"], chair.SHA256[chair.TURN])
        for filename in ("goal_xy_four.json", "goal_xy_final_four.json", "goal_xy_final_sit_v2.json"):
            legacy = json.loads((ROOT / "configs/acp" / filename).read_text())
            for stage in legacy["stages"].values():
                archived = ROOT / stage["script"]
                self.assertEqual(hashlib.sha256(archived.read_bytes()).hexdigest(), stage["sha256"])
                self.assertIn(legacy["index_sha256"], archived.read_text())
        self.assertEqual(cfg["coverage"], dict(flat=60, box58=152, stairs_up=1203, stairs_down=1036, sit=1))
        for suffix in ("", "_final"):
            name = f"t3_acp_stage1_goal_xy{suffix}.sh"
            old = (ROOT / cfg["four"]["script_dir"] / name).read_text()
            current = (ROOT / "configs/dlc" / name).read_text()
            self.assertIn(cfg["four"]["index_sha256"], old)
            data = cfg["release"]["stage1_data"] if suffix == "_final" else cfg
            self.assertIn(data["index_sha256"], current)
            self.assertIn(data["dataset_run"], current)
            self.assertEqual(old.split("cmd=(", 1)[1], current.split("cmd=(", 1)[1])
            stage2_name = name.replace("stage1", "stage2")
            stage2 = (ROOT / "configs/dlc" / stage2_name).read_text()
            self.assertIn(cfg["index_sha256"], stage2)
            self.assertIn(cfg["dataset_run"], stage2)
            original = (ROOT / cfg["legacy"]["script_dir"] / stage2_name).read_text()
            supervision = 'cmd+=(--acp_planner_supervision "${ACP_PLANNER_SUPERVISION:-reference}")\n'
            self.assertEqual(stage2.count(supervision), 1)
            self.assertEqual(
                original.split("cmd=(", 1)[1],
                stage2.replace(supervision, "").split("cmd=(", 1)[1],
            )
        stage3 = (ROOT / "configs/dlc/t3_acp_stage3_goal_xy.sh").read_text()
        self.assertIn(cfg["index_sha256"], stage3)
        self.assertIn(cfg["dataset_run"], stage3)
