from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools/data"))
SPEC = importlib.util.spec_from_file_location("mm_stairs_converter", REPO / "tools/data/t3_mm_stairs_to_npz.py")
converter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(converter)
MODEL = REPO / "assets/t3_27dof/t3_27.xml"
NAMES, ROOT = converter.model_metadata(MODEL)


class MMStairsConversionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.mm = self.base / "mm"
        self.mm.mkdir()
        self.out = self.base / "out"
        self.stairs = self.base / "stairs.h5"
        self.package = self.base / "package.json"
        # Future previews deliberately differ from the realized current poses.
        windows = np.zeros((6, 12, 34), np.float32)
        windows[:, :, 3] = 1
        windows[:, :, 2] = .8
        windows[:, 0, 0] = np.arange(6) * .01
        windows[:, 1:, 0] = 100
        windows[:, :, 7:] = np.arange(27)[::-1] * .01
        np.savez(self.mm / "walk.npz", windows=windows, stable=np.zeros(6, bool))
        manifest = {"package": "fixture", "fps": 50, "points": 12, "joints": NAMES[::-1],
                    "clips": [{"name": "walk", "kind": "walk", "ticks": 6,
                               "sha256": converter.sha256(self.mm / "walk.npz")}]}
        (self.mm / "manifest.json").write_text(json.dumps(manifest))
        self.package.write_text(json.dumps({
            "package_id": "fixture", "timing": {"reference_hz": 50},
            "robot": {"root_link": ROOT, "quaternion_order": "wxyz", "coordinates": converter.COORDINATES,
                      "units": "m,s,rad", "joint_names": NAMES[::-1]}}))
        with h5py.File(self.stairs, "w") as f:
            f.attrs.update(robot_name="T3_27dof", coordinates=converter.COORDINATES, quaternion="wxyz", units="m,s,rad",
                           export_complete=True, fps=30.)
            for name, quality, source_quality, mirrored in [
                ("good.bvh", "ok", "ok", False), ("bad.bvh", "error", "error", False),
                ("bad_M.bvh", "unchecked", "error", True),
                ("warn.bvh", "warning", "warning", False), ("warn_M.bvh", "unchecked", "warning", True),
            ]:
                g = f.create_group(name)
                g.attrs.update(quality_status=quality, source_quality_status=source_quality,
                               mirrored=mirrored, scene_type="stairs_up", collection_source_file="fixture.h5",
                               scene_sha256="fixture")
                g["fps"] = 30.
                g["root_trans"] = np.column_stack((np.arange(4) * .03, np.zeros(4), np.ones(4)))
                g["root_wxyz"] = np.tile([1, 0, 0, 0], (4, 1))
                g["dof_pos"] = np.tile(np.arange(27)[::-1] * .01, (4, 1))
                g["joint_names"] = np.asarray(NAMES[::-1], dtype=h5py.string_dtype())
                t = g.create_group("terrain")
                t.attrs.update(schema="motionbricks-stair-boxes/1", coordinates_already_transformed=True,
                               units="m", type="stairs_up")
                t["box_center"] = [[1., -2., .1]]
                t["box_half_extents"] = [[.5, .2, .1]]
                t["box_size"] = [[1., .4, .2]]
                t["box_quaternion_wxyz"] = [[1., 0, 0, 0]]
                t["ground_plane_normal"] = [0., 0, 1]
                t["ground_plane_offset"] = 0.

    def convert(self):
        return converter.convert(self.mm, self.stairs, self.package, self.out, MODEL)

    def test_realized_timeline_joint_order_resampling_terrain_and_error_pairs(self):
        index = self.convert()
        self.assertEqual(index["num_clips"], 4)
        self.assertEqual(index["num_excluded"], 2)
        terrain = json.loads((self.out / "clips/terrain.json").read_text())
        for row in index["clips"]:
            with np.load(self.out / row["file"]) as d:
                self.assertEqual(d["fps"].item(), 50)
                np.testing.assert_allclose(d["joint_pos"][0], np.arange(27) * .01, atol=1e-7)
                if row["source_dataset"] == "mm_landing_turn10":
                    np.testing.assert_allclose(d["body_pos_w"][:, 0, 0], np.arange(6) * .01, atol=1e-7)
                    self.assertEqual(terrain[Path(row["file"]).stem], [])
                else:
                    self.assertEqual(len(d["joint_pos"]), 6)
                    np.testing.assert_allclose(d["body_pos_w"][:, 0, 0], np.arange(6) * .018, atol=1e-7)
                    self.assertEqual(terrain[Path(row["file"]).stem], [[1., -2., .1, .5, .2, .1, 0.]])
        self.assertEqual(converter.verify_output(self.out, MODEL)["terrain_clips"], 3)
        before = [(self.out / r["file"]).stat().st_mtime_ns for r in index["clips"]]
        self.convert()
        self.assertEqual(before, [(self.out / r["file"]).stat().st_mtime_ns for r in index["clips"]])
        (self.out / "clips/terrain.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Terrain checksum"):
            converter.verify_output(self.out, MODEL)

    def test_mm_mode_keeps_reordered_forecasts_only_for_mm(self):
        index = converter.convert(self.mm, self.stairs, self.package, self.out, MODEL, "motion_matching")
        for row in index["clips"]:
            with np.load(self.out / row["file"]) as data:
                if row["source_dataset"] == "mm_landing_turn10":
                    self.assertEqual(data["mm_version"].item(), 2)
                    self.assertEqual(data["mm_future"].dtype, np.float16)
                    future = data["mm_future"].astype(np.float32)
                    future[..., :3] += data["body_pos_w"]
                    self.assertEqual(future.shape, (6, 11, 34))
                    np.testing.assert_allclose(future[:, :, 0], 100., atol=.032)
                    np.testing.assert_allclose(future[0, 10, 7:], np.arange(27)*.01, atol=1.3e-4)
                    np.testing.assert_allclose(data["body_pos_w"][:, 0, 0], np.arange(6)*.01)
                else:
                    self.assertNotIn("mm_future", data.files)

    def test_slerp_handles_sign_and_rotates_at_correct_rate(self):
        pos = np.zeros((2, 3))
        q = np.array([[1., 0, 0, 0], [-np.sqrt(.5), 0, 0, -np.sqrt(.5)]])
        _, result, _ = converter.resample(pos, q, np.zeros((2, 27)), 25.)
        np.testing.assert_allclose(result[1], [np.cos(np.pi / 8), 0, 0, np.sin(np.pi / 8)], atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(result, axis=-1), 1, atol=1e-6)

    def test_rejects_changed_mm_source_and_tilted_terrain(self):
        with (self.mm / "walk.npz").open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "source checksum"):
            self.convert()
        manifest = json.loads((self.mm / "manifest.json").read_text())
        manifest["clips"][0]["sha256"] = converter.sha256(self.mm / "walk.npz")
        (self.mm / "manifest.json").write_text(json.dumps(manifest))
        # Use a new directory because a failed conversion has an immutable config.
        self.out = self.base / "other_out"
        with h5py.File(self.stairs, "r+") as f:
            f["good.bvh/terrain/box_quaternion_wxyz"][:] = [[np.sqrt(.5), np.sqrt(.5), 0, 0]]
        with self.assertRaisesRegex(ValueError, "upright"):
            self.convert()


if __name__ == "__main__":
    unittest.main()
