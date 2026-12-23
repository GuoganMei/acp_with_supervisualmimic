"""The chair has six boxes, just like some stairs, but needs its own sampling and replay."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from partymimic.acp.hindsight import SuccessfulReplay, STEPS
from partymimic.acp.post import PostTask
from partymimic.acp.stage1 import Stage1


class FourTasks(unittest.TestCase):
    def test_physical_pools(self):
        boxes = torch.full((4, 16, 7), -10.)
        for i, n in enumerate((0, 1, 6, 6)):
            boxes[i, :n] = .25
        m = SimpleNamespace(terrain_boxes=boxes, clip_has_terrain=boxes[:, 0, 2] > -9,
                            names=["flat", "box", "stairs", "sit_chair"], q=torch.zeros(1),
                            clip_len=torch.full((4,), 111), clip_start=torch.arange(4)*111,
                            frame_bin=torch.arange(444))
        task = PostTask.__new__(PostTask)
        with patch("partymimic.acp.labels.Labels"):
            Stage1.__init__(task, None, SimpleNamespace(motion=m), 32, post_envs=4096)
        task.stage, task.dev = 2, "cpu"
        ids = torch.arange(4096)
        frames, _ = task.frames(ids, ids >= 2048)
        self.assertEqual(torch.bincount(frames // 111).tolist(), [2048, 684, 684, 680])
        self.assertTrue((frames % 111 <= 107).all())

    def test_four_reference_fifos(self):
        replay = SuccessfulReplay("cpu", stage=2, seed=0, kinds=4, per_kind=2)
        samples = torch.zeros(4, *replay.samples.shape[1:], dtype=replay.samples.dtype)
        meta = torch.tensor([[100, k, 0.] for k in range(4)])
        for _ in range(3):
            replay.add(samples, meta, torch.ones(4, dtype=torch.bool))
        self.assertEqual(replay.write.tolist(), [3, 3, 3, 3])
        ids = replay.indices(4096)
        self.assertTrue((ids % STEPS < 100).all())
        self.assertTrue((np.abs(np.bincount(ids // (2*STEPS))-1024) < 150).all())
