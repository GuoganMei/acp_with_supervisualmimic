"""Regression test for deterministic flat-ground sessions with both lateral directions."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


HERE = Path(__file__).resolve().parent


class FlatTest(unittest.TestCase):
    def test_standing_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"standing", Path(tmp)/"replay"
            cmd = [sys.executable, HERE/"flat.py"]
            subprocess.run([*cmd, "--standing", "--clips", "2", "--out", a], check=True)
            subprocess.run([*cmd, "--replay-from", a, "--out", b], check=True)
            subprocess.run([sys.executable, HERE/"audit_flat.py", "--out", b], check=True,
                           stdout=subprocess.DEVNULL)
            rows = [json.loads((d/"index.json").read_text())["clips"] for d in (a, b)]
            self.assertEqual(*rows)
            for row in rows[0]:
                self.assertEqual(row["frames"], 3000)
                self.assertEqual(row["mm_version"], 2)
                self.assertEqual(row["events"], [[0, 3000, "idle"]])
            self.assertEqual(json.loads((b/"coverage.json").read_text())["unique_payloads"], 2)

    def test_reproducible_across_workers(self):
        cfg = json.loads((HERE/"flat.json").read_text())
        cfg["clips"] = 3
        runs = []
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp)/"config.json"
            for workers in (1, 2):
                cfg["workers"] = workers
                config.write_text(json.dumps(cfg))
                dst = Path(tmp)/str(workers)
                subprocess.run([sys.executable, HERE/"flat.py", "--config", config, "--out", dst], check=True)
                subprocess.run([sys.executable, HERE/"audit_flat.py", "--out", dst], check=True,
                               stdout=subprocess.DEVNULL)
                report = json.loads((dst/"coverage.json").read_text())
                self.assertEqual(report["frames"], 9000)
                self.assertEqual(report["side_segment_exceptions"], [])
                records = json.loads((dst/"index.json").read_text())["clips"]
                runs.append([c["sha256"] for c in records])
                for record in records:
                    with np.load(dst/record["input"]) as d:
                        self.assertEqual(d["pad"].shape, (3000, 7))
                        self.assertTrue(np.all(np.linalg.norm(d["pad"][:, :2], axis=1) <= 1+1e-12))
            self.assertEqual(runs[0], runs[1])
            self.assertEqual(len(set(runs[0])), 3)


if __name__ == "__main__":
    unittest.main()
