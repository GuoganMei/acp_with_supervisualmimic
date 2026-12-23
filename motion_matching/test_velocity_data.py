"""Offline blind MM integration. Verify both command provenance and the motion response."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from velocity_data import AXES, LIMITS, PACKAGE, SDK, generate, session


class VelocityDataTest(unittest.TestCase):
    def test_ranges(self):
        samples = np.vstack([session(27, i, 400) for i in range(38)])
        self.assertEqual(samples.dtype, np.float32)
        np.testing.assert_allclose(samples.min(0), np.array(LIMITS)[:, 0])
        np.testing.assert_allclose(samples.max(0), np.array(LIMITS)[:, 1])

    @unittest.skipUnless((SDK / "runtime_packages" / PACKAGE).is_dir(), "Blind MM package only needed to generate data")
    def test_blind_commands_and_poses(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "blind"
            generate(out, clips=38, seconds=8, workers=2, seed=27)
            meta = json.loads((out / "index.json").read_text())
            self.assertEqual(meta["velocity_command"]["axes"], list(AXES))
            self.assertEqual(meta["total_frames"], 38 * 400)
            for i, row in enumerate(meta["clips"]):
                with np.load(out / row["file"], allow_pickle=False) as clip:
                    np.testing.assert_array_equal(clip["velocity_command"], session(27, i, 400))
                    self.assertEqual(clip["joint_pos"].shape, (400, 27))
                    self.assertNotIn("mm_future", clip)
                    # Near the end of the first hold check the actual direction, independent of the echo.
                    if i in (0, 15, 16, 25):
                        axis = int(i >= 16)
                        pos = clip["body_pos_w"][:, 0, axis]
                        cmd = clip["velocity_command"][145, axis]
                        self.assertGreater((pos[190] - pos[0]) * np.sign(cmd), 0.4)
                    if i in (26, 31):
                        quat = clip["body_quat_w"][:, 0]
                        yaw = np.unwrap(2 * np.arctan2(quat[:, 3], quat[:, 0]))
                        cmd = clip["velocity_command"][145, 2]
                        self.assertGreater((yaw[190] - yaw[0]) * np.sign(cmd), 0.25)
            duplicate = Path(tmp) / "single"
            generate(duplicate, clips=2, seconds=8, workers=1, seed=27)
            duplicate_meta = json.loads((duplicate / "index.json").read_text())
            self.assertEqual(duplicate_meta["clips"], meta["clips"][:2])


if __name__ == "__main__":
    unittest.main()
