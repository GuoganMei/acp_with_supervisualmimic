from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("t3_converter", REPO / "tools/data/t3_h5_to_npz.py")
converter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(converter)
MODEL = REPO / "assets/t3_27dof/t3_27.xml"
NAMES, ROOT = converter.model_metadata(MODEL)


class ConversionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.raw = self.directory / "raw"
        self.cache = self.directory / "cache"
        self.out = self.directory / "out"
        self.raw.mkdir()
        self.cache.mkdir()

    def write_raw(self, category="sample", frames=59):
        path = self.raw / f"{category}.h5"
        with h5py.File(path, "w") as file:
            for name in ("nested/same_motion", "other_motion"):
                group = file.create_group(name)
                group["root_trans"] = np.arange(frames * 3, dtype=np.float32).reshape(frames, 3) * 0.001
                group["root_wxyz"] = np.tile([1., 0., 0., 0.], (frames, 1))
                group["dof_pos"] = np.tile(np.arange(27)[::-1], (frames, 1)) * 0.01
                group["joint_names"] = np.asarray(NAMES[::-1], dtype=h5py.string_dtype())
                group["fps"] = 50.
        return path

    def write_cache(self, source, suffix, stale=False):
        path = self.cache / f"{source.stem}_{suffix}.h5"
        clips = list(converter.raw_clips(source, NAMES[::-1]))
        with h5py.File(path, "w") as file:
            signature = converter.signature(source)
            if stale:
                signature[0] += 1
            settings = {"source_path": str(source), "source_signature": signature, "fps": 50.,
                        "quaternion_order": "wxyz", "root_body_name": ROOT}
            file.attrs.update(format="supermimic_processed_motion", format_version=1,
                              complete=True, settings=json.dumps(settings), total_frames=sum(len(c[1]) for c in clips))
            file["joint_names"] = np.asarray(NAMES[::-1], dtype=h5py.string_dtype())
            file["motion_names"] = np.asarray([c[0] for c in clips], dtype=h5py.string_dtype())
            file["lengths"] = np.asarray([len(c[1]) for c in clips], dtype=np.int64)
            file["starts"] = np.cumsum(np.r_[0, file["lengths"][:-1]])
            for index, key in enumerate(("root_pos_w", "root_quat_w", "joint_pos"), 1):
                file[key] = np.concatenate([c[index] for c in clips])
        return path

    def test_raw_conversion_preserves_order_frames_and_category_identity(self):
        self.write_raw("one")
        self.write_raw("two")
        manifest = converter.convert(self.raw, None, self.out, MODEL)
        self.assertEqual(manifest["num_clips"], 4)
        self.assertEqual(manifest["total_frames"], 236)
        self.assertEqual(len({c["file"] for c in manifest["clips"]}), 4)
        for clip in manifest["clips"]:
            converter.verify_clip(self.out, clip, NAMES, arrays=True)
            with np.load(self.out / clip["file"]) as data:
                np.testing.assert_allclose(data["joint_pos"][0], np.arange(27) * .01, atol=1e-7)
        before = [(self.out / c["file"]).stat().st_mtime_ns for c in manifest["clips"]]
        converter.convert(self.raw, None, self.out, MODEL)
        self.assertEqual(before, [(self.out / c["file"]).stat().st_mtime_ns for c in manifest["clips"]])

    def test_cache_selection_rejects_stale_version_and_reorders_joints(self):
        source = self.write_raw()
        valid = self.write_cache(source, "valid")
        self.write_cache(source, "stale", stale=True)
        self.assertEqual(converter.choose_cache(source, self.cache, ROOT), valid)
        manifest = converter.convert(self.raw, self.cache, self.out, MODEL)
        self.assertEqual(manifest["datasets"][0]["cache"], str(valid))
        with np.load(self.out / manifest["clips"][0]["file"]) as data:
            np.testing.assert_allclose(data["joint_pos"][0], np.arange(27) * .01, atol=1e-7)

    def test_corrupted_output_is_not_reused(self):
        self.write_raw()
        manifest = converter.convert(self.raw, None, self.out, MODEL)
        path = self.out / manifest["clips"][0]["file"]
        path.write_bytes(b"corrupted")
        with self.assertRaisesRegex(ValueError, "checksum"):
            converter.convert(self.raw, None, self.out, MODEL)

    def test_resume_cleans_interrupted_files_and_rejects_changed_source(self):
        source = self.write_raw()
        converter.convert(self.raw, None, self.out, MODEL)
        temporary = self.out / "clips/.converting-interrupted.npz"
        temporary.write_bytes(b"partial")
        converter.convert(self.raw, None, self.out, MODEL)
        self.assertFalse(temporary.exists())
        with h5py.File(source, "r+") as file:
            file.attrs["changed"] = True
        with self.assertRaisesRegex(ValueError, "new output directory"):
            converter.convert(self.raw, None, self.out, MODEL)

    def test_invalid_boundaries_and_quaternions_fail(self):
        source = self.write_raw()
        cache = self.write_cache(source, "invalid")
        with h5py.File(cache, "r+") as file:
            file["starts"][1] += 1
        with self.assertRaisesRegex(ValueError, "boundaries"):
            list(converter.cache_clips(cache, NAMES))
        with h5py.File(source, "r+") as file:
            file["other_motion/root_wxyz"][0] = 0
        with self.assertRaisesRegex(ValueError, "quaternion"):
            converter.convert(self.raw, None, self.out, MODEL)
        self.assertFalse((self.out / "index.json").exists())


if __name__ == "__main__":
    unittest.main()
