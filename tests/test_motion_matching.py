"""Issued forecasts, actual reference states, mixed clips and end-of-clip semantics."""
from pathlib import Path
import hashlib
import json
import os
from unittest.mock import patch
import tempfile
import unittest

import numpy as np
import torch

from partymimic.kinematics import Kinematics
from partymimic.motion import MotionLib
from partymimic.mm_format import encode_future
from partymimic.robot import get_robot


class MotionMatchingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = get_robot("t3_27dof")
        cls.kin = Kinematics(cls.robot, "cpu")

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.poses = np.zeros((14, 34), np.float32)
        self.poses[:, 0] = np.arange(14) * .01
        self.poses[:, 2] = .8
        self.poses[:, 3] = 1
        self.base = dict(body_pos_w=self.poses[:, None, :3], body_quat_w=self.poses[:, None, 3:7],
                         joint_pos=self.poses[:, 7:], fps=np.array([50.]), joint_names=self.robot.joint_names)
        self.future = np.repeat(self.poses[:, None], 11, axis=1)
        # Issue 0 predicts a constant speed, issue 1 changes it. Both predict time 10.
        self.future[0, :, 0] = np.arange(1, 12) * .02
        self.future[1, :, 0] = .01 + np.arange(1, 12) * .03
        self.future[:, :, 7] = np.arange(1, 12) * .04
        self.future[:, -1, 7] += .04
        self.future[-1, :, 1] = 1.
        self.metadata = dict(motion_format="motion_matching", mm_version=1, mm_future=self.future)
        self.save()

    def save(self, **kwargs):
        np.savez(self.root/"a.npz", **{**self.base, **self.metadata, **kwargs})

    def lib(self, mode="motion_matching"):
        return MotionLib.from_dir(str(self.root), self.robot, self.kin, "cpu", mode)

    def test_published_cache_reuses_exact_mixed_library(self):
        self.root = self.root/"clips"
        self.root.mkdir()
        self.save()
        np.savez(self.root/"b.npz", **self.base)
        raw = json.dumps({"clips": [{"file": "clips/b.npz"}, {"file": "clips/a.npz"}]}).encode()
        (self.root.parent/"index.json").write_bytes(raw)
        frames = torch.arange(28)
        with patch.dict(os.environ, PM_LAZY_FK="1", PM_MOTION_CACHE=""):
            ref = self.lib()
            os.environ.update(PM_MOTION_CACHE=str(self.root.parent/"cache"),
                              MOTION_INDEX_SHA256=hashlib.sha256(raw).hexdigest())
            self.lib()
            with patch("partymimic.motion._index_windows", side_effect=AssertionError):
                hit = self.lib()
            self.assertEqual(hit.names, ref.names)
            self.assertIs(hit.kin, self.kin)
            for k, v in vars(ref).items():
                if isinstance(v, torch.Tensor):
                    torch.testing.assert_close(getattr(hit, k), v, rtol=0, atol=0)
            torch.testing.assert_close(hit.goal(frames, 10), ref.goal(frames, 10), rtol=0, atol=0)
            for actual, expected in zip(hit.ref_state(frames), ref.ref_state(frames)):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            os.environ["MOTION_INDEX_SHA256"] = "invalid"
            with self.assertRaisesRegex(ValueError, "manifest changed"):
                self.lib()

    def test_independent_windows_and_reference_state(self):
        mm, ordinary = self.lib(), self.lib("ordinary")
        f = torch.arange(14)
        windows = mm.mm_window(f, 10)
        np.testing.assert_array_equal(windows[:, 1:], self.future)
        np.testing.assert_array_equal(windows[:, 0], self.poses)
        for actual, wanted in zip(mm.ref_state(f), ordinary.ref_state(f)):
            torch.testing.assert_close(actual, wanted)
        g = mm.goal(f, 10).reshape(-1, 10, 69)
        torch.testing.assert_close(g[0, :, 9], torch.ones(10), atol=1e-5, rtol=0)
        torch.testing.assert_close(g[1, :, 9], torch.full((10,), 1.5), atol=1e-5, rtol=0)
        self.assertAlmostEqual(float(g[0, 9, 0]), .2)
        self.assertAlmostEqual(float(g[1, 8, 0]), .27)
        self.assertAlmostEqual(float(g[0, 9, 42]), .3, places=5)  # +11 contributes to velocity at +10
        self.assertAlmostEqual(float(g[-1, 0, 1]), 1.)
        torch.testing.assert_close(mm.future_joints(f, 3), g[:, :3, 15:42])
        torch.testing.assert_close(mm.goal(f, 3), g[:, :3].flatten(1))
        self.assertAlmostEqual(float(ordinary.goal(f, 10)[0, 9*69]), .1)
        with self.assertRaisesRegex(ValueError, "goal frames"):
            mm.goal(f, 11)

    def test_mixed_ordinary_stairs_and_sparse_keypoints(self):
        np.savez(self.root/"b.npz", **self.base)
        mm, ordinary = self.lib(), self.lib("ordinary")
        self.assertEqual(mm.mm_clips, 1)
        f = torch.arange(14, 28)
        for interface in ("joint", "sparse5"):
            for lib in (mm, ordinary):
                lib.set_interface(interface, self.robot.tracked_bodies)
            torch.testing.assert_close(mm.goal(f, 10), ordinary.goal(f, 10), atol=1e-5, rtol=1e-5)
            self.assertAlmostEqual(float(mm.goal(torch.tensor([13]), 10)[0, 1]), 1.)
            self.assertEqual(float(mm.goal(torch.tensor([27]), 10)[0, 1]), 0.)

    def test_mixed_precision_decodes_relative_xyz_and_normalizes_quaternions(self):
        self.poses[:, 0] += 50
        self.future[:, :, 0] += 50
        self.future[..., 3:7] = [np.cos(.4), 0, 0, np.sin(.4)]
        self.save()  # fp32 v1
        packed = encode_future(self.future, self.poses[:, :3], "mixed")
        self.assertEqual(packed["mm_version"], 2)
        self.assertEqual(packed["mm_future"].dtype, np.float16)
        self.assertAlmostEqual(float(packed["mm_future"][0, 0, 0]), .02, places=5)
        np.savez(self.root/"b.npz", **self.base, **packed)
        np.savez(self.root/"c.npz", **self.base)  # ordinary in the same directory
        lib = self.lib()
        self.assertEqual(lib.mm_clips, 2)
        f = torch.arange(14)
        reference = lib.mm_window(f, 10)
        decoded = lib.mm_window(f+14, 10)
        self.assertEqual(decoded.dtype, torch.float32)
        torch.testing.assert_close(decoded[:, 0], reference[:, 0], rtol=0, atol=0)
        torch.testing.assert_close(decoded[:, :, :3], reference[:, :, :3], rtol=0, atol=.0001)
        torch.testing.assert_close(decoded[..., 3:7].norm(dim=-1), torch.ones(14, 12))
        self.assertTrue(torch.isfinite(lib.goal(f+14, 10)).all())
        self.assertAlmostEqual(float(lib.mm_window(f+28, 10)[-1, -1, 1]), 0.)
        # v1 must never interpret a half displacement as a global position.
        self.save(mm_future=packed["mm_future"])
        with self.assertRaisesRegex(ValueError, "dtype"):
            self.lib()

    def test_reject_invalid_or_absent_forecasts(self):
        for bad in (dict(mm_version=3), dict(mm_version=2), dict(fps=[60]), dict(joint_names=self.robot.joint_names[::-1]),
                    dict(mm_future=self.future[:, :10]), dict(mm_future=np.zeros_like(self.future))):
            self.save(**bad)
            with self.assertRaises(ValueError):
                self.lib()
        np.savez(self.root/"a.npz", **self.base)
        with self.assertRaisesRegex(ValueError, "mm_future"):
            self.lib()


if __name__ == "__main__":
    unittest.main()
