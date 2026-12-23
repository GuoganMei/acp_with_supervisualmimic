"""Check that the fixed Stage 1 pool contains measurements, never oracle points."""
import unittest
from types import SimpleNamespace
import torch
from partymimic.acp.hindsight import Recorder, SuccessfulReplay
from partymimic.acp.post import PostTask
from partymimic.acp.planner import ContactActor, INPUT


class FrozenRollouts(unittest.TestCase):
    def test_measured_not_oracle(self):
        p = PostTask.__new__(PostTask)
        p.supervision = "stage1_rollout"
        p.building_stage1 = True
        p.stage, p.mixed, p.aligned, p.goals = 2, False, False, None
        p.replay = SuccessfulReplay("cpu", stage=2, seed=1, kinds=4, per_kind=1)
        p.recorder = Recorder(4, "cpu")
        p.actor = ContactActor()
        p.goal_mask = torch.zeros(4, dtype=torch.bool)
        p.sensor = SimpleNamespace(duration=torch.zeros(4, 9), position=torch.zeros(4, 9, 3))
        p.sensor.position[:, 0, 0] = .25
        p.real_stats, p.diag = torch.zeros(4, 4), torch.zeros(3)
        p.sit = [3]
        boxes = torch.full((4, 2, 7), -10.)
        boxes[1:, 0] = .1
        boxes[2:, 1] = .1
        ids = torch.arange(4)
        first = ids * 25
        p.m = SimpleNamespace(clip_id=ids.repeat_interleave(25), clip_start=first, clip_end=first+24,
                              clip_len=torch.full((4,), 25), terrain_boxes=boxes,
                              velocity_command=torch.zeros(100, 3))
        p.boxes = lambda xi: boxes
        p.labels = SimpleNamespace(active=torch.zeros(100,9,dtype=torch.bool),
                                   targets=lambda f: (torch.full((4,9,3), .4), torch.ones(4,9,dtype=torch.bool)))
        env = SimpleNamespace(f=first.clone(), xi=None, state=lambda: (torch.zeros(4,3),torch.eye(3).repeat(4,1,1)))
        def reset(mask):
            env.f[mask] = first[mask]
        def step(action):
            t = env.f-first
            load = torch.zeros(4,9)
            load[t>=5,0] = 50.
            out = dict(ep_step=t, f=env.f.clone(), done=t==23, term=t<0, support=load, r=t.float())
            p.observe(out)
            env.f += 1
            return out
        env.step_core, env.reset_masked = step, reset
        history = torch.zeros(4,10,87)
        p.build_stage1_replay(env, lambda: p.stage1_step(env, history))
        self.assertEqual(p.replay.accepted.tolist(), [1]*4)
        self.assertIsNone(p.recorder)
        self.assertFalse(p.building_stage1)
        x, target, valid = p.replay.sample(512)
        self.assertTrue(valid.any())
        self.assertFalse(valid[:,1:].any())
        self.assertTrue((target[valid][:,0] == .25).all())
        self.assertEqual(x.shape, (512, INPUT))
        p.tick, p.planner_credit, p.args = 0, 0, SimpleNamespace(acp_updates_per_24=10)
        for _ in range(24):
            p.collected()
        self.assertEqual(p.planner_credit,240)
        self.assertEqual(p.replay.accepted.tolist(), [1]*4)
