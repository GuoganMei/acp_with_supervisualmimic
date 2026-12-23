"""A, B, C must share the same deployment interface and learning inputs on contact rows."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from partymimic.acp import variants
from partymimic.acp.hindsight import Recorder, SuccessfulReplay
from partymimic.acp.planner import ContactActor, Planner
from partymimic.acp.post import PostTask
from partymimic.acp.post_reward import PostReward
from partymimic.acp.svm_goal import svm_goal
from partymimic.acp.v5 import V5Tracker
from partymimic.buffer import ReplayBuffer
from partymimic.networks import Critic
from partymimic.terrain import PARK


def inputs(n=8):
    m = SimpleNamespace(q=torch.randn(60, 27), qd=torch.randn(60, 27),
                        root_p=torch.randn(60, 3), root_R=torch.eye(3).repeat(60, 1, 1),
                        velocity_command=torch.randn(60, 3),
                        clip_id=torch.zeros(60, dtype=torch.long), clip_end=torch.tensor([59]))
    f = torch.arange(n)
    state = torch.randn(n, 3, requires_grad=True), torch.eye(3).repeat(n, 1, 1)
    history = torch.randn(n, 10, 87, requires_grad=True)
    return m, f, state, history


class Stage2Variants(TestCase):
    def setUp(self):
        torch.manual_seed(29)

    def test_initial_planner_matches_47607_recipe(self):
        ContactActor()
        expected = Planner().state_dict()
        for mixed in (True, False):
            torch.manual_seed(29)
            variants.AlignedActor(mixed=mixed)
            torch.testing.assert_close(Planner().state_dict(), expected, atol=0, rtol=0)

    def test_decoder_frozen_but_differentiable(self):
        actor = ContactActor()
        actor.dec.requires_grad_(False)
        self.assertEqual(variants.policy_mlps(actor), [actor.contact_encoder])
        actor(torch.randn(4, 963)).square().sum().backward()
        self.assertTrue(all(p.grad is None for p in actor.dec.parameters()))
        self.assertGreater(actor.contact_encoder[0].weight.grad.norm(), 0.)

    def test_same_state_teacher_and_stopped_latent_gradient(self):
        motion, frames, state, history = inputs()
        first = V5Tracker(svm=True)
        ck = dict(args=dict(robot="t3_27dof", acp=True, acp_v5=True, acp_dual_encoder=True,
                            acp_svm_goal=True, hist=10), pi=first.state_dict())
        expected = first.encode(svm_goal(motion, frames, state))
        for mixed in (True, False):
            student = variants.AlignedActor(mixed=mixed).from_stage1(ck)
            self.assertEqual(student.enc in variants.policy_mlps(student), mixed)
            z = student.reference_z(motion, frames, state)
            torch.testing.assert_close(z, expected)
            self.assertEqual(z.shape, (len(frames), 32))
            moved = state[0] + .2, state[1]
            self.assertGreater((student.reference_z(motion, frames, moved) - z).abs().max(), 0.)
            packed = torch.randn(len(frames), 963, requires_grad=True)
            error = student.alignment(motion, frames, state, packed)
            torch.testing.assert_close(error, (student.contact_encoder(packed).tanh() - expected).square().mean(-1))
            error.mean().backward()
            for t in (packed, state[0], history, *student.dec.parameters(), *student.enc.parameters()):
                self.assertIsNone(t.grad)
            self.assertGreater(student.contact_encoder[0].weight.grad.norm(), 0.)

    def test_pools_replay_and_branch_means(self):
        n = 4096
        env = torch.arange(n)
        flat = env < n // 2
        box = ~flat & (env % 8 < 4)
        stairs = ~flat & ~box
        tag = variants.reference_lanes(env)
        self.assertEqual([(int((tag & k).sum()), int((~tag & k).sum())) for k in (flat, box, stairs)],
                         [(512, 1536), (256, 768), (256, 768)])
        buffer = ReplayBuffer(5, 128, "cpu", 27, 3)
        buffer.fields["acp_reference"] = ((), torch.bool)
        buffer.data["acp_reference"] = torch.zeros(5, 128, dtype=torch.bool)
        motion = inputs()[0]
        for i in range(9):
            row = {k: torch.zeros_like(data[0]) for k, data in buffer.data.items()}
            row["acp_reference"] = tag[:128]
            row["ep_step"] = (torch.arange(128, dtype=torch.int32) + i) % 4
            row["f"].fill_(59 if i == 6 else i)
            buffer.add(row)
        s, h = variants.mixed_starts(buffer, motion, 1024, 32, 10)
        self.assertTrue(torch.equal(s["acp_reference"], tag[s["env"]]))
        self.assertTrue(torch.equal(s["acp_reference"], tag[:1024]))
        self.assertTrue((s["f"] + 32 <= 59).all())
        torch.testing.assert_close(s["f"], h["f"][:, -1])
        # Labels are read from buffer storage, not inferred from sampled environment ids.
        buffer.data["acp_reference"].copy_((env[:128] % 4 == 1)[None].expand(5, -1))
        changed, _ = variants.mixed_starts(buffer, motion, 1024, 32, 10)
        self.assertTrue(torch.equal(changed["acp_reference"], changed["env"] % 4 == 1))
        j = torch.randn(n, requires_grad=True)
        loss = variants.branch_objective(j)
        torch.testing.assert_close(loss, -.25*j[tag].mean() - .75*j[~tag].mean())
        loss.backward()
        torch.testing.assert_close(j.grad, torch.full_like(j, -1/n))
        for eta, obstacle in ((0., .1), (.5, .06), (1., .02)):
            w = variants.alignment_weight(flat, torch.tensor(eta))
            torch.testing.assert_close(w[flat], torch.full_like(w[flat], .1))
            torch.testing.assert_close(w[~flat], torch.full_like(w[~flat], obstacle))

    def test_mixed_reward_partitions_and_time_order(self):
        reward = object.__new__(variants.MixedReward)
        reward.original = SimpleNamespace(reward=lambda state, *a, **kw: state[0] + 100)
        reward.task = SimpleNamespace(sensor=SimpleNamespace(surface=SimpleNamespace(total=torch.ones(8))))
        x = torch.arange(24.)
        with patch.object(PostReward, "compute", lambda self, state, *a, **kw: state[0] + 10):
            for y, measured in ((x, None), (x[:8], x[:8])):
                out = reward.compute((y,), y, y, y, y, (x[:8],), y, y, None, None,
                                     prediction=y if measured is None else None, measured=measured)
                torch.testing.assert_close(out, y + torch.where(y % 4 == 0, 100., 10.))

    def test_reference_episodes_excluded_from_hindsight(self):
        task = object.__new__(PostTask)
        task.mixed = task.aligned = True
        n = 8
        ids = torch.arange(n)
        task.reference = variants.reference_lanes(ids)
        task.m = SimpleNamespace(clip_id=torch.zeros(12, dtype=torch.long), clip_start=torch.tensor([0]),
                                 clip_len=torch.tensor([12]), terrain_boxes=torch.tensor([[PARK, PARK]]))
        task.labels = SimpleNamespace(active=torch.zeros(12, 9, dtype=torch.bool))
        task.goals, task.goal_mask = None, torch.zeros(n, dtype=torch.bool)
        task.branch_steps = torch.zeros(3, 2, dtype=torch.long)
        task.real_stats, task.diag = torch.zeros(3, 4), torch.zeros(3)
        task.sensor = SimpleNamespace(position=torch.zeros(n, 9, 3))
        task.features = ids[:, None].float().expand(-1, 625)
        task.pose = torch.zeros(n, 3), torch.tensor([[1., 0.]] * n)
        task.recorder = Recorder(n, "cpu")
        replay = SuccessfulReplay("cpu", stage=2, seed=0, per_kind=8)
        for t in range(11):
            out = dict(f=torch.full_like(ids, t), ep_step=torch.full_like(ids, t), r=torch.zeros(n),
                       done=torch.full_like(task.reference, t == 10), term=task.goal_mask, support=torch.ones(n, 9))
            task.observe(out)
            self.assertTrue(out["acp_reference"].equal(task.reference))
        task.recorder.flush(replay)
        self.assertEqual(replay.accepted.tolist(), [6, 0, 0])
        self.assertEqual(replay.samples[:6, 0, 0].tolist(), [1, 2, 3, 5, 6, 7])
        self.assertEqual(task.branch_steps[0].tolist(), [66, 22])

    def test_reference_actions_never_use_planner_and_export_is_contact_only(self):
        m, f, state, history = inputs()
        task = object.__new__(PostTask)
        task.mixed = True
        task.stage = 2
        task.actor = variants.AlignedActor(mixed=True)
        task.planner = Planner()
        task.m = m
        task.eta_obs = torch.tensor(1.)
        task.boxes = lambda x: x
        task.labels = SimpleNamespace(targets=lambda i: (torch.randn(len(i), 9, 3), torch.ones(len(i), 9).bool()))
        terrain = torch.tensor([PARK] * len(f))
        errors = []
        with patch.object(task.planner, "plan", wraps=task.planner.plan) as oracle:
            acts, target, features, plan = task.policy(history, state, terrain, f, None, None, errors)
            self.assertEqual(oracle.call_args.args[0].shape, (6, 625))
        self.assertEqual(errors[0].shape, (6,))
        self.assertTrue(all(t[::4].count_nonzero() == 0 for t in (target, features, plan)))
        reference = task.actor.reference_action(m, history, state, f)
        torch.testing.assert_close(acts[::4], reference[::4])
        acts[::4].square().sum().backward()
        self.assertGreater(task.actor.enc[0].weight.grad.norm(), 0.)
        self.assertGreater(task.actor.dec[0].weight.grad.norm(), 0.)
        self.assertEqual(task.actor.contact_encoder[0].weight.grad.count_nonzero(), 0)
        critic, trained = Critic(20), Critic(21)
        trained.load_state_dict(variants.extend_critic(critic.state_dict()))
        x = torch.randn(len(f), 20)
        critic_x = torch.cat((x, torch.zeros(len(x), 1)), -1)
        torch.testing.assert_close(trained(critic_x), critic(x))
        with torch.no_grad():
            trained.net[0].weight[:, -1].normal_()
            trained.norm.mean[-1] = .25
            trained.norm.var[-1] = .1875
        ck = dict(pi=task.actor.state_dict(), pi_live=task.actor.state_dict(), critic=trained.state_dict())
        variants.export_checkpoint(ck, True)
        self.assertIn("enc.0.weight", ck["acp_reference"])
        deployed = ContactActor()
        for name in ("pi", "pi_live"):
            deployed.load_state_dict(ck[name], strict=True)
        deploy, _ = deployed.act(task.planner, history, state, terrain, m.velocity_command[f])
        torch.testing.assert_close(variants.contact_rows(acts), variants.contact_rows(deploy))
        critic.load_state_dict(ck["critic"])
        torch.testing.assert_close(critic(x), trained(critic_x))
        self.assertFalse(torch.allclose(critic(x), trained(torch.cat((x, torch.ones(len(x), 1)), -1))))
