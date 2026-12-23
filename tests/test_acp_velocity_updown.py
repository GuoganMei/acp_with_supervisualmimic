"""Reproducible Stage 1 defaults, matching geometry and separate command conventions."""

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from partymimic.acp import chair
from tools.data.acp_velocity_updown import descent_command

ROOT = Path(__file__).resolve().parents[1]
DLC = ROOT / "configs/dlc"


class ReleaseDefaults(unittest.TestCase):
    def test_descent_is_forward_and_time_preserving(self):
        boxes = [[0., .25*i, .075*i, .6, .125, .075*i, 0.] for i in range(1, 7)]
        t = np.arange(201) / 50
        y = 2 - .2*t - .1*t**2
        root = np.column_stack((t * .2, y, 1.72 - .9*t/4))
        src = root.copy()
        cmd = descent_command(root, boxes)
        self.assertEqual(cmd.dtype, np.float32)
        np.testing.assert_array_equal(root, src)
        np.testing.assert_allclose(cmd[25:-25, 0], .2 + .2*t[25:-25], atol=1e-6)
        np.testing.assert_array_equal(cmd[:, 1:], 0)
        np.testing.assert_allclose(cmd[[0, -1], 0], [.25, .95], atol=1e-6)
        with self.assertRaisesRegex(ValueError, "ascent"):
            descent_command(root[::-1], boxes)

    def test_chair_prefix_and_stop_match_play(self):
        from motion_matching.acp_chair import builtin_velocity
        with np.load(chair.ASSETS / chair.DEFAULT / "mm_inputs.npz", allow_pickle=False) as z:
            ctrl = z["control"]
        cmd = chair.builtin_velocity(chair.TURN, chair.FRAMES)
        np.testing.assert_array_equal(cmd, builtin_velocity(chair.TURN, chair.FRAMES))
        np.testing.assert_array_equal(cmd[:291], ctrl[:, :3].astype(np.float32))
        np.testing.assert_array_equal(cmd[291:], 0.)
        self.assertEqual(cmd.shape, (525, 3))
        self.assertTrue((cmd[:, 0] < 0).any())

    def test_velocity_keeps_L_recipe_and_archived_hash(self):
        version = json.loads((ROOT/"configs/acp/versions.json").read_text())["1"]
        active, archived = DLC/"t3_acp_stage1.sh", ROOT/version["script"]
        self.assertEqual(hashlib.sha256(archived.read_bytes()).hexdigest(), version["script_sha256"])
        def dry(path):
            return subprocess.check_output(["bash", path, "--dry-run"], text=True).splitlines()
        new, old = dry(active), dry(archived)
        self.assertEqual(shlex.split(new[-1]), shlex.split(old[-1]))
        self.assertNotIn("goal_xy", new[-1])
        self.assertIn("updown", new[0])
        self.assertNotEqual(new[1], old[1])
        self.assertIn("316bae5ef273009d0161fb0355236a934cd6015cf5048ba5e778086899fc02ca", active.read_text())

    def test_chain_uses_same_filtered_data_and_preserves_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp).resolve()
            for i in [1, 2]:
                (job / f"stage{i}").mkdir()
                shutil.copy(DLC/f"t3_acp_stage{i}_goal_xy_final.sh", job/f"stage{i}/train.sh")
            shutil.copy(DLC/"t3_acp_goal_xy_chain.sh", job/"train.sh")
            def folders(**kwargs):
                env = {k: v for k, v in os.environ.items() if not k.startswith("ACP_")}
                log = subprocess.check_output(["bash", job/"train.sh", "--dry-run"], env=dict(env, **kwargs), text=True)
                return [s.split("=", 1)[1] for s in log.splitlines() if s.startswith("MOTION_DIR=")]
            stage1, stage2 = folders()
            self.assertIn("mixed1h_noplan_f60", stage1)
            self.assertEqual(stage2, stage1)
            self.assertEqual(folders(ACP_STAGE1_GOAL_DATA="/data/new/clips"), ["/data/new/clips", stage2])
            shutil.copy(DLC/"archive/goal_xy_sitv2/t3_acp_stage1_goal_xy_final.sh", job/"stage1/train.sh")
            self.assertEqual(folders(), [str(job/"data/clips"), stage2])
