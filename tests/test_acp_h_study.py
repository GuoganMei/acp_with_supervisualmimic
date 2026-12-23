"""Contracts for the opt-in G3 -> Stage 2 H comparisons."""

import json
import os
import shlex
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, skipUnless

import torch

from partymimic.acp import h_study, variants
from partymimic.acp.h_guidance import constants, mix_gradients, straight_through
from partymimic.acp.planner import ContactActor, Planner, reference_targets
from partymimic.acp.post import ReferenceReplay, world_plan
from partymimic.acp.post_reward import PostReward, planned_contact
from scripts.dlc.prepare_acp_stage2_h import CONFIG, ROOT, materialize


class Contracts(TestCase):
    def test_seven_standalone_recipes(self):
        cfg = json.loads(CONFIG.read_text())

        def read(path):
            env = dict(
                os.environ,
                ACP_GOAL_PARENT="/wrong/last.pt",
                ACP_PLANNER_SUPERVISION="hindsight",
                ACP_INIT_SHA256="wrong",
                ACP_GOAL_DATA="wrong",
            )
            raw = subprocess.check_output(["bash", str(path), "--dry-run"], text=True, env=env)
            return shlex.split(raw.splitlines()[-1])[2:], raw

        base, _ = read(ROOT / cfg["base"]["script"])
        base[base.index("--init") + 1] = cfg["parent"]["path"]
        base[base.index("--acp_planner_supervision") + 1] = "reference"
        self.assertEqual(set(cfg["groups"]), {f"H{i}" for i in range(1, 8)})
        with tempfile.TemporaryDirectory() as folder:
            for name, exp in cfg["groups"].items():
                job = materialize(cfg, name, Path(folder) / name)
                self.assertEqual({x.name for x in job.iterdir()}, {"train.sh", "job.yaml"})
                args, raw = read(job / "train.sh")
                self.assertIn("MOTION_DIR=" + cfg["libraries"][exp["library"]]["path"], raw)
                self.assertEqual(name in h_study.START_BANK, exp["library"] == "starts")
                self.assertIn("export ACP_INIT_SHA256=" + cfg["parent"]["sha256"], (job / "train.sh").read_text())
                expected = base.copy()
                if name == "H7":
                    expected[expected.index("--pi_lr_mult") + 1] = "0.035"
                expected += ["--acp_latent_dim", "32", "--acp_h_study", name]
                for key in ("model_batch", "model_horizon", "ratio", "progress", "unlock"):
                    if key in exp:
                        expected.extend(["--acp_h_" + key, str(exp[key])])
                self.assertEqual(args, expected)
                self.assertEqual(args[args.index("--acp_stage") + 1], "2")
                self.assertEqual(args[args.index("--acp_command") + 1], "goal_xy")
                self.assertIn("gpuCount: 1", (job / "job.yaml").read_text())
                self.assertRaises(FileExistsError, materialize, cfg, name, job)

    def test_rebase_then_visibility_and_replay(self):
        f = torch.arange(4)
        ref_p = torch.tensor([[1.0, 2.0, 0.84]]).repeat(4, 1)
        ref_R = torch.eye(3).repeat(4, 1, 1)
        # First two are flat, third is an obstacle, last is stationary.
        m = SimpleNamespace(
            root_p=ref_p,
            root_R=ref_R,
            clip_id=f,
            clip_has_terrain=torch.tensor([0, 0, 1, 0]).bool(),
            root_v=torch.zeros_like(ref_p),
            root_w=torch.zeros_like(ref_p),
            h_valid=torch.tensor([1, 1, 1, 0]).bool(),
        )
        points = torch.tensor([1.45, 2.15, 0.02]).repeat(4, 9, 1)
        points[:, 2, 0] = 2.0
        valid = torch.ones(4, 9, dtype=torch.bool)
        labels = SimpleNamespace(targets=lambda ids: (points[ids], valid[ids]))
        rot = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]).repeat(4, 1, 1)
        p = ref_p + torch.tensor([-0.63, 0.02, 0.07])
        state = (p, rot)
        old, ok = reference_targets(state, points, valid)
        loc, mask = h_study.local_targets(m, labels, state, f)
        self.assertFalse(ok[:, 0].any())
        self.assertEqual(mask[:, 0].tolist(), [True, True, False, False])
        self.assertFalse(mask[:, 2].any())
        torch.testing.assert_close(loc[0, 0], torch.tensor([0.45, 0.15, -0.89]))
        torch.testing.assert_close(world_plan(state, loc)[0, 0, :3], p[0] + torch.tensor([-0.15, 0.45, -0.89]))
        torch.testing.assert_close(loc[2], old[2])
        replay = ReferenceReplay(4, 1, "cpu", 0, 4)
        replay.record(f[:, None].float(), state, labels, f, False, m)
        replay.commit()
        x, y, v = replay.sample(100)
        idx = x[:, 0].long()
        torch.testing.assert_close(y, loc[idx])
        self.assertTrue(torch.equal(v, mask[idx]))
        m.root_w[3, 2] = 0.8
        self.assertFalse(h_study.stationary(m, f).any())

    def test_empty_plan_and_standing(self):
        plan = torch.zeros(6, 9, 3)
        plan[4:, 0, 0] = 0.2
        support = torch.ones(6, 9)
        support[2, 1] = 0.0
        velocity = torch.zeros(6, 3)
        velocity[3, 0] = 1.0
        state = (None, None, velocity, torch.zeros_like(velocity))
        idle = torch.tensor([0, 1, 1, 1, 0, 1]).bool()
        old = planned_contact(plan, plan)
        self.assertTrue((old == 1.5).all())
        score = h_study.plan_score(old, plan, state, support, idle)
        torch.testing.assert_close(score, torch.tensor([0.0, 1.5, 0.0, 0.0, 1.5, 0.0]), atol=1.0e-6, rtol=0.0)

    def test_ste_hard_forward_and_isolation(self):
        torch.manual_seed(8)
        actor, planner = ContactActor(2), Planner(2)
        actor.dec.requires_grad_(False)
        from partymimic.acp.planner import HISTORY

        xyz, w, logit = planner(torch.randn(4, HISTORY + 2 + 187))
        logit = logit - logit.detach() - 1
        plan, gap = straight_through(xyz, w, logit)
        self.assertTrue(torch.equal(plan, Planner.decode(xyz, w, logit)))
        self.assertEqual(plan.count_nonzero().item(), 0)
        self.assertGreater(gap, 0)
        with constants(actor):
            action = actor(actor.pack(torch.randn(4, 870), torch.randn(4, 187), plan, torch.randn(4, 2)))
            action.square().mean().backward()
        self.assertTrue(actor.contact_encoder[0].weight.requires_grad)
        self.assertFalse(actor.dec[0].weight.requires_grad)
        self.assertTrue(all(p.grad is None for p in actor.parameters()))
        for layer in (planner.occupancy, planner.attention):
            self.assertGreater(sum(p.grad.norm() for p in layer.parameters() if p.grad is not None), 0)
        param = torch.nn.Parameter(torch.ones(2))
        param.grad = torch.tensor([1.0, 0.0])
        mix_gradients([param], [torch.tensor([0.0, 100.0])], 0.2)
        torch.testing.assert_close(param.grad, torch.tensor([1.0, 0.2]))
        *_, ok = mix_gradients([param], [torch.tensor([0.0, float("nan")])], 0.2)
        self.assertFalse(ok)
        torch.testing.assert_close(param.grad, torch.tensor([1.0, 0.2]))

    def test_h5_frozen_reference_and_shared_decoder(self):
        actor = variants.AlignedActor(mixed=True, command_dim=2, freeze_reference=True)
        self.assertEqual(variants.policy_mlps(actor), [actor.dec, actor.contact_encoder])
        n = 60
        m = SimpleNamespace(
            q=torch.randn(n, 27),
            qd=torch.randn(n, 27),
            root_p=torch.randn(n, 3),
            root_R=torch.eye(3).repeat(n, 1, 1),
            clip_end=torch.tensor([n - 1]),
            clip_id=torch.zeros(n, dtype=torch.long),
        )
        f = torch.arange(8)
        state = torch.randn(8, 3, requires_grad=True), m.root_R[f]
        history = torch.randn(8, 10, 87)
        packed = torch.randn(8, 962, requires_grad=True)
        mse = actor.alignment(m, f, state, packed).sum()
        mse.backward()
        self.assertIsNone(packed.grad)
        self.assertIsNone(state[0].grad)
        self.assertTrue(all(p.grad is None for p in actor.dec.parameters()))
        self.assertGreater(actor.contact_encoder[0].weight.grad.norm(), 0)
        actor.reference_action(m, history, state, f).square().mean().backward()
        self.assertTrue(all(p.grad is None for p in actor.enc.parameters()))
        self.assertGreater(actor.dec[0].weight.grad.norm(), 0)
        ck = {
            "pi": actor.state_dict(),
            "critic": {
                "net.0.weight": torch.zeros(3, 5),
                "net.0.bias": torch.zeros(3),
                "norm.mean": torch.zeros(5),
                "norm.var": torch.ones(5),
            },
        }
        variants.export_checkpoint(ck, True)
        deploy = ContactActor(2)
        deploy.load_state_dict(ck["pi"], strict=True)
        torch.testing.assert_close(actor(packed), deploy(packed), atol=0, rtol=0)

    @skipUnless(os.getenv("PM_ACP_FOUR_DIR"), "needs four terrain clips")
    def test_h4_complete_g3_flat_hybrid_and_d_on_obstacles(self):
        from partymimic.acp.hybrid_reward import HybridReward
        from partymimic.acp.stage1 import Stage1
        from partymimic.dr import XiLayout
        from partymimic.kinematics import Kinematics
        from partymimic.mdp import MDP
        from partymimic.motion import MotionLib
        from partymimic.robot import get_robot

        path = Path(os.environ["PM_ACP_FOUR_DIR"])
        robot = get_robot("t3_27dof")
        kin = Kinematics(robot, "cpu")
        clips = [
            str(next(path.glob(p))) for p in ("stairs_up*.npz", "mm__xy*.npz", "sit_walk_turn.npz", "box58*.npz")
        ]
        m = MotionLib(clips, kin, "cpu", robot.load_motion)
        m.set_terrain(str(path))
        mdp = MDP(
            kin,
            m,
            torch.tensor(robot.default_joint_pos_list()),
            XiLayout(robot, "cpu").dim,
            robot.sensing,
            proprio_only=True,
        )
        task = Stage1(robot, mdp, 32, post_envs=16)
        task.variant, task.goals = "l_body", None
        layout = SimpleNamespace(slices={})
        d = PostReward(task, robot, layout)
        g3 = HybridReward(task)
        task.study = "H4"
        h4 = PostReward(task, robot, layout)
        f = (m.clip_start + 25).repeat(2)
        flat = ~m.clip_has_terrain[m.clip_id[f]]
        ref = m.ref_state(f)
        state = tuple((x + (0.03 if i != 1 else 0)).detach().requires_grad_() for i, x in enumerate(ref))
        a = torch.randn_like(state[4]) * 0.1
        args = state, f, a, a * 0.7, -a, ref, a.new_zeros(len(f), 28)
        task.sensor = SimpleNamespace(surface=SimpleNamespace(total=a.new_full((len(f), 9), 9.0)))
        task.plan_world = a.new_ones(len(f), 9, 4)
        for eta in (0.0, 0.5, 1.0):
            task.eta_rew = torch.tensor(eta)
            for imagine in (True, False):

                def score(reward, imagine=imagine):
                    if imagine:
                        if reward is g3:
                            return reward.reward(*args, prediction=a[:, :18])
                        return reward.imagination(*args, task.plan_world, None, None, a[:, :18])[0]
                    forces = task.sensor.surface.total if reward is g3 else torch.zeros_like(a[:, :9])
                    return reward.reward(*args, measured=forces, motor=(state[4], state[5], a))

                actual = score(h4)
                expected = torch.where(flat, score(g3), score(d))
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                if imagine:
                    for x, y in zip(
                        *(torch.autograd.grad(t.sum(), state, retain_graph=True) for t in (expected, actual))
                    ):
                        torch.testing.assert_close(x, y)
                        self.assertTrue(torch.isfinite(y).all())

    @skipUnless(os.getenv("PM_ACP_H_LIBRARY"), "needs the complete immutable H3/H7 bank")
    def test_real_mixed_start_distributions(self):
        import numpy as np

        from partymimic.acp.goals import STAND
        from partymimic.robot import get_robot

        root = Path(os.environ["PM_ACP_H_LIBRARY"])
        index = json.loads((root / "index.json").read_text())
        bank = json.loads((root / "h_windows.json").read_text())
        extra = {row["name"]: row for k in ("start", "turn") for row in bank[k]}
        names = [Path(r["file"]).stem for r in index["clips"]]
        lengths = torch.tensor([r["frames"] for r in index["clips"]])
        terrain = torch.tensor([r["category"] != "flat" for r in index["clips"]])
        offset = lengths.cumsum(0) - lengths
        valid = torch.zeros(index["total_frames"], dtype=torch.bool)
        defaults = np.array(get_robot("t3_27dof").default_joint_pos_list())
        self.assertEqual(len(extra), 512)
        for i, name in enumerate(names):
            if terrain[i]:
                continue
            with np.load(root / "clips" / (name + ".npz")) as z:
                v = z["goal_valid"]
                start = int(offset[i])
                valid[start : start + len(v)] = torch.tensor(v)
                if name in extra:
                    event = extra[name]
                    self.assertTrue(np.allclose(z["joint_pos"][:126], defaults[None], atol=1e-6))
                    self.assertTrue(np.allclose(z["body_pos_w"][:126, 0, 2], STAND))
                    self.assertFalse(v[:150].any())
                    self.assertTrue(v[150:].all())
                    with np.load(root / "clips" / (event["source"] + ".npz")) as orig:
                        for k in ("goal_valid", "goal_xy", "body_pos_w", "body_quat_w", "joint_pos"):
                            self.assertTrue(np.array_equal(z[k][150:], orig[k][event["t"] : event["t"] + 121]))
                elif name in bank["hold"]:
                    self.assertFalse(v.any())
                else:
                    for t in bank["walk"].get(name, []):
                        self.assertTrue(v[t : t + 101].all())
                    for t in bank["stop"].get(name, []):
                        self.assertTrue(v[t : t + 75].all() and not v[t + 75 : t + 101].any())
        m = SimpleNamespace(
            names=names,
            clip_start=offset,
            clip_len=lengths,
            h_valid=valid,
            clip_has_terrain=terrain,
            q=torch.tensor([]),
        )
        torch.manual_seed(0)
        for tag, counts in (("H3", [1024, 512, 205, 205, 102, 2048]), ("H7", [1536, 384, 0, 128, 0, 2048])):
            sampler = h_study.StartSampler(m, 4096, root / "clips", tag)
            self.assertEqual(sampler.counts, counts)
            starts = torch.stack([sampler.sample(torch.arange(2048)) for _ in range(100)])
            clip = torch.searchsorted(offset, starts, right=True) - 1
            self.assertFalse(terrain[clip].any())
            aug = sampler.start_lane[:2048]
            wait = (offset[clip] + 150 - starts)[:, aug]
            self.assertTrue(torch.equal(torch.unique(wait), torch.arange(25, 151)))
            self.assertEqual({names[i] for i in clip[:, aug].unique().tolist()}, set(extra))
            self.assertFalse(any(names[i].startswith("zz_h_") for i in clip[:, ~aug].unique().tolist()))
