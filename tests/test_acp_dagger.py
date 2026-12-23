"""Direct Stage 1 reference/contact policies and real-state online DAgger."""
import hashlib
import json
import shlex
import subprocess
import unittest
from pathlib import Path

import torch

from partymimic.acp import dagger
from partymimic.acp.stage1 import Tracker, reference_lanes
from partymimic.objective import actor_objective


class DirectDagger(unittest.TestCase):
    @staticmethod
    def inputs(n=16):
        p = torch.randn(n, 3)
        state = p, torch.eye(3).expand(n, 3, 3)
        box = torch.tensor([[1., 0., .29, .8, .4575, .29, 0.]]).expand(n, -1)
        xyz = p[:, None] + torch.rand(n, 9, 3) * .4
        return (torch.randn(n, 5, 87), state, box, xyz, torch.ones(n, 9, dtype=torch.bool),
                torch.randn(n, 2), torch.randn(n, 630))

    def test_separate_direct_policies_and_student_observations(self):
        model = dagger.DaggerTracker(student_rl=False)
        self.assertFalse(set(model.student.parameters()) & set(model.teacher.parameters()))
        for net, width in ((model.teacher.net, 1067), (model.student.net, 527)):
            self.assertEqual([m.in_features for m in net if isinstance(m, torch.nn.Linear)], [width, 1024, 512, 256])
            self.assertEqual(net[-1].out_features, 27)
            self.assertEqual(sum(isinstance(m, torch.nn.ELU) for m in net), 3)
        self.assertFalse(any("enc" in k or "dec" in k for k in model.state_dict()))
        buf = dagger.DaggerReplay(16, 3, "cpu")
        ref = reference_lanes(torch.arange(16))
        inputs = self.inputs()
        h, state, box, xyz, valid, cmd, goal = inputs
        actions = model.collect(buf, *inputs)
        expert = model.teacher(h, goal, cmd).clamp(-20, 20)
        contact = model.student(*inputs[:-1])
        torch.testing.assert_close(actions, torch.where(ref[:, None], expert, contact))
        obs, cues, targets = buf.rows[0].split((435, 92, 27), dim=1)
        self.assertEqual(buf.writes.item(), 1)
        self.assertFalse(buf.rows.requires_grad)
        torch.testing.assert_close(targets, expert[~ref])
        torch.testing.assert_close(obs, h[~ref].flatten(1))
        torch.testing.assert_close(cues[:, -2:], cmd[~ref])
        torch.testing.assert_close(model.student_action(h[~ref], cues), contact[~ref])
        a = model.mixed(*inputs, ref)
        b = model.mixed(*inputs[:-1], goal + 2, ref)
        torch.testing.assert_close(a[~ref], b[~ref], rtol=0, atol=0)
        self.assertFalse(torch.equal(a[ref], b[ref]))
        flipped = model.mixed(h, state, box, xyz, ~valid, cmd, goal, ref)
        torch.testing.assert_close(a[ref], flipped[ref], rtol=0, atol=0)
        self.assertFalse(torch.equal(a[~ref], flipped[~ref]))
        for _ in range(3):
            model.collect(buf, *self.inputs())
        self.assertEqual(buf.writes.item(), 4)
        self.assertFalse(torch.equal(targets, expert[~ref]))
        batch = buf.sample(256)
        self.assertTrue(all(torch.isfinite(t).all() for t in batch))

    def test_dagger_and_mbrl_gradients_do_not_cross(self):
        def total_grad(net):
            return sum(float(p.grad.abs().sum()) for p in net.parameters() if p.grad is not None)
        for agent_rl in (False, True):
            model = dagger.DaggerTracker(student_rl=agent_rl)
            data = self.inputs()
            buf = dagger.DaggerReplay(16, 2, "cpu")
            model.collect(buf, *data)
            batch = tuple(x.detach().requires_grad_() for x in buf.sample(12))
            loss, rmse2 = model.imitate(batch)
            loss.backward()
            self.assertFalse(rmse2.requires_grad)
            self.assertTrue(all(x.grad is None for x in batch))
            self.assertGreater(total_grad(model.student), 0.)
            self.assertEqual(total_grad(model.teacher), 0.)
            model.zero_grad(set_to_none=True)
            mask = reference_lanes(torch.randperm(16))
            a = model.mixed(*data, mask)
            r = -(a - .2).square().mean(1)
            J, _, _ = actor_objective(torch.stack([r, r]), torch.zeros(2, 16), r, .99, loop_cumprod=True)
            dagger.branch_loss(J, mask, agent_rl).backward()
            self.assertGreater(total_grad(model.teacher), 0.)
            self.assertEqual(total_grad(model.student) > 0, agent_rl)
            self.assertTrue(all(p.grad is None or p.grad.isfinite().all() for p in model.parameters()))
            out = dagger.with_branch(a[None].expand(3, -1, -1), mask.expand(3, -1))
            torch.testing.assert_close(out[..., -1], mask.expand(3, -1).float())

    def test_branch_means_and_partially_filled_buffer(self):
        returns = torch.tensor([1., 2., 9., 100.], requires_grad=True)
        mask = torch.tensor([True, True, True, False])
        self.assertEqual(dagger.branch_loss(returns, mask, True), -52.)
        self.assertEqual(dagger.branch_loss(returns, mask, False), -2.)
        buf = dagger.DaggerReplay(16, 64, "cpu")
        buf.rows.fill_(float('nan'))
        model = dagger.DaggerTracker(student_rl=False)
        model.collect(buf, *self.inputs())
        self.assertTrue(all(torch.isfinite(x).all() for x in buf.sample(512)))

    def test_checkpoint_can_run_student_without_teacher(self):
        pair = dagger.DaggerTracker(student_rl=True)
        ck = dict(pi=pair.state_dict(), pi_live=pair.state_dict())
        dagger.export_policies(ck)
        student = Tracker(command_dim=2, hidden=dagger.WIDTHS)
        teacher = dagger.ReferencePolicy()
        student.load_state_dict(ck["pi"], strict=True)
        teacher.load_state_dict(ck["acp_teacher"], strict=True)
        restored = dagger.DaggerTracker(student_rl=True)
        restored.load_state_dict(ck["pi_live"], strict=True)
        inp = self.inputs()
        torch.testing.assert_close(student(*inp[:-1]), restored.student(*inp[:-1]))
        torch.testing.assert_close(teacher(inp[0], inp[-1], inp[-2]), restored.teacher(inp[0], inp[-1], inp[-2]))

    def test_runs_match_except_for_student_mbrl(self):
        base = Path(__file__).resolve().parents[1] / 'configs/dlc'
        def args(suffix):
            p = base / f't3_acp_stage1_goal_xy_{suffix}.sh'
            cmd = subprocess.check_output(['bash', str(p), '--dry-run'], text=True)
            return shlex.split(cmd.splitlines()[-1])[2:], next(
                row for row in p.read_text().splitlines() if row.startswith('export MOTION_INDEX_SHA256='))
        common, digest = args("single")
        for mode in ("only", "rl"):
            cmd, sha = args("dagger_"+mode)
            self.assertEqual(sha, digest)
            i = cmd.index("--acp_dagger")
            self.assertEqual(cmd[i:i+6], ["--acp_dagger", mode, "--acp_dagger_steps", "64", "--acp_dagger_weight", "0.1"])
            self.assertEqual(cmd[:i]+cmd[i+6:], common)
            self.assertFalse({"--acp_dual_encoder", "--acp_v5", "--acp_future_weight"} & set(cmd))

    def test_dlc_and_play_refer_to_the_same_runs(self):
        root = Path(__file__).resolve().parents[1]
        registry = json.loads((root / "configs/acp/stage1_dagger.json").read_text())
        play = (root / "scripts/play_acp.sh").read_text()
        self.assertEqual(tuple(registry["actor"]["hidden"]), dagger.WIDTHS)
        self.assertEqual(registry["dagger"]["capacity"], registry["dagger"]["steps"] * registry["envs"] // 2)
        self.assertEqual(len({v["snapshot_sha256"] for v in registry["groups"].values()}), 1)
        for mode, item in registry["groups"].items():
            self.assertEqual(item["student_mbrl"], mode == "rl")
            self.assertEqual(hashlib.sha256((root / item["script"]).read_bytes()).hexdigest(), item["script_sha256"])
            self.assertIn(registry["index_sha256"], (root / item["script"]).read_text())
            self.assertIn(item["run"], item["job_url"])
            line = next(line for line in play.splitlines() if line.lstrip().startswith(item["play"] + ")"))
            self.assertIn(item["run"], line)
