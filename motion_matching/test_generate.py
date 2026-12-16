"""End-to-end check using the actual mm_core and PartyMimic writer."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


class RolloutTest(unittest.TestCase):
    def test_seed_and_format(self):
        here = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as tmp:
            runs = []
            for label in ("a", "b"):
                dst = Path(tmp) / label
                subprocess.run([sys.executable, here / "generate.py", "--out", dst,
                                "--clips", "2", "--seconds", "5", "--seed", "17"], check=True)
                index = json.loads((dst / "index.json").read_text())
                self.assertTrue(index["complete"])
                self.assertEqual(index["total_frames"], 500)
                self.assertEqual(len(index["clips"]), 2)
                runs.append([clip["sha256"] for clip in index["clips"]])
                for clip in index["clips"]:
                    with np.load(dst / clip["file"]) as data:
                        self.assertEqual(data["fps"].item(), 50)
                        self.assertEqual(data["joint_pos"].shape, (250, 27))
                        self.assertEqual(data["joint_names"].tolist(), index["joint_names"])
                        p = data["body_pos_w"]
                        self.assertEqual(p.shape, (250, 1, 3))
                        self.assertGreater(np.linalg.norm(np.diff(p[:, 0, :2], axis=0), axis=1).sum(), 0.1)
                        q = data["body_quat_w"][:, 0]
                        np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1, atol=1e-6)
                        self.assertTrue(((q[1:] * q[:-1]).sum(axis=1) >= 0).all())
            self.assertEqual(runs[0], runs[1])
            self.assertNotEqual(*runs[0])


if __name__ == "__main__":
    unittest.main()
