"""Invariants of ACP hindsight, asymmetric curricula, stage transfer and gradients."""
import unittest
from types import SimpleNamespace

import torch
from torch import nn
from partymimic.acp.goals import Goals, difficulty, goal_command, goal_failure
from partymimic.acp.hindsight import (STEPS, Recorder, SuccessfulReplay, label_contacts,
                                     qualify_goal, qualify_reference)
from partymimic.acp.planner import (INPUT, ContactActor, Planner, choose_plan, planner_loss,
                                   reference_plan, schedules)
from partymimic.acp.post import PostTask, clip_goal_value, goal_value_guard, load_world
from partymimic.optim import FlatAdam
from partymimic.acp.post_reward import auxiliary_loss, command_error, goal_terms, planned_contact
from partymimic.acp.v5 import V5Tracker
from partymimic.rotations import quat_to_mat
from partymimic.terrain import PARK, top


class Planning(unittest.TestCase):
    def test_handover(self):
        self.assertEqual(schedules(40, 50, 100, 100), (0., 0.))
        self.assertEqual(schedules(125, 50, 100, 100), (.75, .25))
        self.assertEqual(schedules(200, 50, 100, 100), (1., 1.))
        with self.assertRaises(ValueError):
            schedules(0, 0, 0, 1)
        p = torch.ones(2, 9, 3)
        mix = choose_plan(p, -p, .5, torch.tensor([.3, .6]))
        torch.testing.assert_close(mix, torch.stack((p[0], -p[1])))

    def test_supervision(self):
        model = Planner()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 786993 + 60 * 128)
        x = torch.randn(5, INPUT)
        xyz, weights, logits = model(x)
        torch.testing.assert_close(weights.sum(-1), torch.ones_like(logits))
        target = xyz[:, :9]
        mask = torch.rand_like(logits) > .5
        a, b = planner_loss(xyz, weights, logits, target, mask)
        (a+b).backward()
        for p in model.parameters():
            self.assertTrue(p.grad.isfinite().all() and p.grad.abs().sum() > 0)
        logit = torch.zeros_like(logits)
        logit[:, 0] = .001
        points = model.decode(xyz, weights, logit)
        self.assertEqual(points[:, 1:].count_nonzero(), 0)
        self.assertTrue((points[:, :1] == xyz).all(-1).any(-1).all())
        dummy = planner_loss(xyz, weights, logits, target, ~torch.ones_like(mask))
        self.assertEqual(dummy[0], 0)
        self.assertTrue(dummy[1].isfinite())
        # A 3 cm shift on the correct surface beats an exact XY match 50 cm below.
        scan = torch.tensor([[[0., 0., -.50], [.03, 0., 0.]]])
        pred = torch.tensor([[[.95, .05]]])
        target = torch.zeros(1, 1, 3)
        pos = torch.ones(1, 1)
        a = planner_loss(scan, pred, pos, target, pos.bool())[0]
        b = planner_loss(scan, pred.flip(-1), pos, target, pos.bool())[0]
        self.assertGreater(a, b)

    def test_exact_contact_transfer(self):
        legacy = V5Tracker(svm=True)
        args = dict(robot="t3_27dof", acp=True, acp_v5=True, acp_dual_encoder=True, acp_svm_goal=True, hist=10)
        actor = ContactActor().from_stage1(dict(pi=legacy.state_dict(), args=args))
        self.assertFalse(hasattr(actor, "enc"))
        history = torch.randn(4, 10, 87)
        state = torch.randn(4, 3), quat_to_mat(torch.randn(4, 4))
        boxes = torch.randn(4, 7, 7)
        cmd = torch.randn(4, 3, requires_grad=True)
        xyz = state[0][:, None] + torch.randn(4, 9, 3) * .25
        valid = torch.rand(4, 9) > .4
        plan = reference_plan(state, xyz, valid)
        obs, heights, inputs = actor.sense(history, state, boxes, cmd)
        reconstructed = actor(actor.pack(obs, heights, plan, cmd))
        torch.testing.assert_close(reconstructed, legacy(history, state, boxes, xyz, valid, cmd), rtol=0, atol=0)
        torch.testing.assert_close(inputs[:, 435:438], cmd)
        reconstructed.sum().backward()
        self.assertTrue((cmd.grad.abs() > 0).all())
        self.assertEqual(inputs.shape, (4, 625))

    def test_labels(self):
        pose = torch.zeros(3, 100, 5)
        pose[..., 4] = 1  # pi/2 yaw
        pose[..., 2] = .84
        xyz = torch.zeros(3, 100, 9, 3)
        xyz[..., 1] = .32
        xyz[..., 0] = .12
        load = torch.zeros(3, 100, 9)
        load[:, :9, 0] = 3.
        load[:, 10:20, 0] = 1.
        load[:, 75:85, 0] = 1.01
        load[:, :11, 1] = 25.
        load[:, 16:28, 2] = 9.
        xyz[:, 16:28, 2, 0] = .51
        before = torch.zeros(3, 9, dtype=torch.bool)
        before[0, 1] = True
        target, valid = label_contacts(pose, xyz, load, torch.tensor([100, 84, 85]), before)
        self.assertFalse(valid[0, 0, 0])
        self.assertTrue(valid[0, 1, 0])
        self.assertTrue(valid[0, 75, 0])
        self.assertFalse(valid[0, 76, 0])
        self.assertFalse(valid[1, :, 0].any())
        self.assertTrue(valid[2, 1, 0])
        self.assertFalse(valid[:, :, 2].any())
        self.assertFalse(valid[0, 0, 1])
        self.assertTrue(valid[1, 0, 1])
        torch.testing.assert_close(target[0, 1, 0], torch.tensor([.32, -.12, -.84]))
        self.assertEqual(target[~valid].count_nonzero(), 0)

    def test_recorder_boundary(self):
        rec = Recorder(2, "cpu")
        rec.raw.fill_(float("nan"))
        rec.geom.fill_(float("nan"))
        buf = SuccessfulReplay("cpu", stage=2, seed=0, per_kind=2)
        for t in range(38):
            yes = torch.tensor([True, True])
            done = yes & (t == 19)
            tick = torch.tensor([t % 20, t % 20])
            rec.record(tick, torch.full((2, INPUT), float(t)), torch.zeros(2, 3), torch.tensor([[1., 0.]]*2),
                       torch.ones(2, 9, 3)*.3, torch.ones(2, 9)*float(3 <= t < 15)*10, done,
                       torch.tensor([True, False]), torch.tensor([0, 1]), torch.zeros(2), tick+1)
            if done.any():
                rec.reset(done, tick, ~yes)
        rec.flush(buf)
        self.assertEqual(len(buf), 20)
        self.assertEqual(buf.samples[0, :20, 0].tolist(), list(range(20)))
        self.assertTrue(buf.samples[0, :4, -9:].all())
        self.assertFalse(buf.samples[0, 4:20, -9:].any())
        self.assertTrue((buf.sample(100)[0][:, 0] < 20).all())

    def test_goal_cutoff_precedes_recorder_limit(self):
        rec = Recorder(4, "cpu")
        yes = torch.ones(4, dtype=torch.bool)
        rec.record(torch.tensor([749, 749, 749, 399]), torch.zeros(4, INPUT), torch.zeros(4, 3),
                   torch.tensor([[1., 0.]]*4), torch.zeros(4, 9, 3), torch.zeros(4, 9), yes, yes,
                   torch.tensor([3]*4), torch.zeros(4), torch.tensor([200, 500, 520, 750]))
        self.assertEqual(rec.pending[:, 1].tolist(), [200, 500, 500, 400])
        self.assertEqual(rec.pending[:, 2].tolist(), [200, 500, 416, 400])

    def test_success_and_quality(self):
        self.assertTrue(qualify_reference(10, 90, 100))
        self.assertFalse(qualify_reference(11, 100, 100))
        self.assertFalse(qualify_reference(0, 89, 100))
        self.assertFalse(qualify_goal(torch.tensor(.1), torch.tensor(.11)))
        buf = SuccessfulReplay("cpu", stage=3, seed=0, per_kind=2, per_tile=1)
        m = torch.tensor([[20., 0., 0.], [60., 13., 3.], [60., 13., 6.], [60., 13., 1.]])
        samples = torch.arange(4.).half().view(4, 1, 1).expand(4, STEPS, INPUT+36)
        buf.add(samples, m, torch.ones(4, dtype=torch.bool))
        self.assertEqual(len(buf), 80)
        x = buf.sample(5000)[0][:, 0]
        self.assertLess(abs((x == 3).float().mean().item() - .75), .03)
        self.assertFalse(((x == 1) | (x == 2)).any())

    def test_new_world_outputs(self):
        base, next_world = nn.Module(), nn.Module()
        base.net = nn.Sequential(nn.Linear(32, 84))
        next_world.net = nn.Sequential(nn.Linear(32, 102))
        load_world(next_world, base.state_dict(), True)
        x = torch.rand(5, 32)
        torch.testing.assert_close(base.net(x), next_world.net(x)[:, :84])
        pred = torch.randn(4, 8, 36, requires_grad=True)
        loss = auxiliary_loss(pred, torch.zeros(4, 8, 27), torch.ones(4, 8))
        loss.backward()
        self.assertTrue(pred.grad.isfinite().all())
        self.assertTrue((pred.grad[..., 18:].abs() > 0).all())

    def test_goal_critic_warmup_does_not_change_target_or_stall_guard(self):
        class ConstantValue(nn.Module):
            def __init__(self):
                super().__init__()
                self.bias = nn.Parameter(torch.tensor([17.]))
                self.norm = SimpleNamespace(update=lambda x: None)

            def forward(self, x):
                return self.bias.expand(x.shape[:-1])

        # .17 / (1-gamma) is just above the value cap. An unclipped warmup
        # drives its loss to zero, then the EMA guard rejects all clipped fits.
        critic = ConstantValue()
        task = SimpleNamespace(goal_critic=critic, goal_opt=FlatAdam(critic.parameters(), .001), dev="cpu",
                               args=SimpleNamespace(v_clip=16., v_clip_raw=True, critic_epochs=1,
                                                    critic_minibatches=4, v_guard=5.))
        for name in ("goal_loss", "goal_skip", "goal_ema", "goal_weight", "goal_sat"):
            setattr(task, name, torch.zeros(()))
        data = torch.zeros(3, 8, 4), torch.full((2, 8), .17), torch.zeros(2, 8)

        def targets(v, r, d):
            return r + .99 * (1-d) * v[1:]

        for weight in (0., 1.):
            task.goal_weight.fill_(weight)
            before = float(critic.bias.detach()[0])
            PostTask.fit_goal(task, data, targets)
            self.assertLess(float(critic.bias.detach()[0]), before)
            self.assertEqual(task.goal_sat.item(), 1.)
        self.assertEqual(task.goal_skip.item(), 0.)
        self.assertEqual(task.goal_opt.n_step.item(), 8.)
        self.assertEqual(clip_goal_value(torch.tensor(19.), 0.).item(), 19.)

    def test_goal_guard_handles_a_persistent_finite_shift(self):
        # DLC 47656 at iteration 2700. With no update to the rejected mean
        # even a sustained finite loss of .015 would be rejected forever.
        initial = torch.tensor(.0016)
        for loss, norm in ((float("nan"), 1.), (.015, float("inf")), (float("inf"), 0.)):
            accept, ema = goal_value_guard(torch.tensor(loss), torch.tensor(norm), initial, 5.)
            self.assertFalse(accept)
            self.assertEqual(ema, initial)
        accept, ema = goal_value_guard(torch.tensor(1.e10), torch.tensor(.5), initial, 5.)
        self.assertFalse(accept)
        torch.testing.assert_close(ema, initial * 1.04)
        accept, _ = goal_value_guard(torch.tensor(.02), torch.tensor(.5), ema, 5.)
        self.assertFalse(accept)
        accepted = []
        for _ in range(100):
            accept, ema = goal_value_guard(torch.tensor(.015), torch.tensor(.5), ema, 5.)
            accepted.append(bool(accept))
        self.assertFalse(accepted[0])
        self.assertGreater(sum(accepted), 75)
        accept, _ = goal_value_guard(torch.tensor(1.e10), torch.tensor(1.), ema, 0.)
        self.assertTrue(accept)

    def test_goals(self):
        g = Goals(120, "cpu")
        g.level.copy_(torch.arange(120) % 10)
        boxes, route, _ = g.draw()
        self.assertTrue((boxes[..., 3:6] > 0).all())
        floor = top(boxes, route[:, :1], route[:, 1:2])
        torch.testing.assert_close(floor[:, 0]+.836, route[:, 2])
        level, rate = difficulty(torch.tensor([5, 5, 9, 0, 5]), torch.ones(5),
                                 torch.tensor([.31, 1.5, .2, 2., .2]), torch.tensor([0,0,0,0,1]).bool())
        self.assertEqual(level.tolist(), [6, 4, 9, 0, 5])
        state = route[:, :3], torch.eye(3).expand(120, 3, 3)
        self.assertEqual(goal_command(state, route)[:, :2].abs().max(), 0)
        self.assertFalse(goal_failure(state, boxes, False).any())

    def test_differentiable_terms(self):
        x = torch.rand(8, 9, 3, requires_grad=True)
        target = torch.ones_like(x)
        target[:, 2:] = 0
        planned_contact(x, target).sum().backward()
        self.assertEqual(x.grad[:, 2:].count_nonzero(), 0)
        self.assertGreater(x.grad[:, :2].norm(), 0.)
        n = 4
        state = torch.zeros(n,3), torch.eye(3).repeat(n, 1, 1), torch.zeros(n,3,requires_grad=True), None, torch.zeros(n,27), None
        route = torch.tensor([[3., 0., 0., 0., .6, 0., 0.]] * n)
        inputs = (state, route, torch.zeros(n,9), torch.zeros(27), state[1], state[0], torch.zeros(n,2,3),
                  torch.zeros(n,9), torch.zeros(n,9))
        imag = goal_terms(*inputs, True)
        real = goal_terms(*inputs, False)
        for key in real:
            torch.testing.assert_close(real[key], imag[key])
        sum(imag.values()).sum().backward()
        self.assertTrue((state[2].grad[:,0] > 0).all())

    def test_motion_free_and_handover_actions(self):
        """Shuffle scratch frames and privileged terrain type without changing either actor input."""
        from partymimic.acp.post import PostTask
        n = 4
        task = object.__new__(PostTask)
        task.stage = 3
        task.actor = ContactActor()
        task.planner = Planner()
        task.m = SimpleNamespace(velocity_command=torch.randn(7, 3))
        task.boxes = lambda x: x
        history = torch.randn(n, 10, 87)
        state = torch.randn(n, 3), torch.eye(3).repeat(n, 1, 1)
        boxes = torch.tensor([PARK] * n)
        route = torch.tensor([[3., 0., .836, 0., .8, 0., 0.]] * n)
        frames = torch.arange(n)
        goal = torch.ones(n, dtype=torch.bool)
        a, plan, features, _ = task.action(history, state, boxes, frames, route, goal)
        route[:, 5:] = torch.randint(0, 3, (n, 2)).float() + 1
        task.m.velocity_command.fill_(float("nan"))
        changed = task.action(history, state, boxes, frames+2, route, goal)
        for first, second in zip((a, plan, features), changed):
            torch.testing.assert_close(first, second, atol=0., rtol=0.)
        # The deployable path has no reference lookup (even in a paired test).
        cmd = goal_command(state, route)
        deploy, _ = task.actor.act(task.planner, history, state, boxes, cmd)
        torch.testing.assert_close(deploy, a, atol=0., rtol=0.)
        task.stage = 2
        task.eta_obs = torch.tensor(1.)
        task.m.velocity_command[:n] = cmd
        task.labels = SimpleNamespace(targets=lambda i: (torch.randn(n, 9, 3), torch.ones(n, 9).bool()))
        stage2, *_ = task.action(history, state, boxes, frames, None, None)
        torch.testing.assert_close(stage2, deploy, atol=0., rtol=0.)

    def test_goal_admission_and_curriculum(self):
        g = Goals(6, "cpu")
        g.route[:, 0] = 4.
        g.route[:, 2] = .836
        g.level.fill_(5)
        g.ema.fill_(.5)
        state = g.route[:, :3].clone()
        state[1, 0] -= .19
        state[3, 0] -= .4
        state[5, 2] += .11
        no = torch.zeros(6, dtype=torch.bool)
        g.advance(state, torch.full((6,), 50.), torch.full((6,), 10), no, no)
        state[:, 0] -= 1.5
        done = ~no
        term = no.clone()
        term[3] = True
        tile, cost, accepted = g.advance(state, torch.full((6,), 50.), torch.full((6,), 11), done, term)
        self.assertEqual(g.level.tolist(), [5, 6, 5, 5, 5, 4])
        self.assertEqual(tile[1::2].tolist(), [8, 18, 28])
        self.assertEqual(accepted[1::2].tolist(), [True, True, False])
        self.assertEqual(g.cutoff[1::2].tolist(), [10, 750, 10])
        torch.testing.assert_close(cost, torch.full((6,), .5))

    def test_goal_diagnostics_reject_bypass_and_short_stop(self):
        g = Goals(12, "cpu")
        g.route[:, :3] = torch.tensor([3., 0., .84])
        g.level.fill_(6)
        obstacle = torch.tensor([[1.7, 0., .29, .46, .8, .29, torch.pi/2]]*12)
        rot = torch.eye(3).expand(12, 3, 3)
        no = torch.zeros(12, dtype=torch.bool)
        p = g.route[:, :3].clone()
        p[3] = torch.tensor([2.37, .4, 1.25])
        p[9] = torch.tensor([1.7, .6, 1.25])
        g.measure_outcome((p, rot), obstacle, no, no)
        self.assertTrue(g.over_box[3])
        self.assertFalse(g.over_box[9])
        p.copy_(g.route[:, :3])
        for i in range(20):
            p[11, 2] = .7 if i == 0 else .84
            g.measure_outcome((p, rot), obstacle, ~no if i == 19 else no, no)
        self.assertEqual(g.outcomes[16].tolist(), [2, 2, 1])
        self.assertEqual(g.outcomes[26].tolist(), [2, 1, 1])
        self.assertEqual(g.outcomes[6].tolist(), [2, 2, 2])
        self.assertTrue((g.best == 1e3).all())  # Diagnostics cannot change admission.

    def test_handover_checkpoint_gate(self):
        from partymimic.acp.post import PostTask
        task = object.__new__(PostTask)
        task.stage = 3
        with self.assertRaisesRegex(ValueError, "handover"):
            task.initialize({"args": {"acp_stage": 2}, "acp_state": {"eta_rew": .99}}, None, None)
        for obs, updates in ((.9, 100), (1., 0)):
            with self.assertRaisesRegex(ValueError, "handover"):
                task.initialize({"args": {"acp_stage": 2}, "acp_state": {
                    "eta_rew": 1., "eta_obs": obs, "updates": updates}}, None, None)
        with self.assertRaisesRegex(ValueError, "Stage 3"):
            task.initialize({"args": {}}, None, None)

    def test_joystick_regularizer_frame_masks_and_gradients(self):
        # At 90 degrees, world y is the forward direction and world -x is lateral.
        rot = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]).expand(6, -1, -1)
        v = torch.tensor([[0., .3, 0.], [0., 0., 0.], [0., 0., 0.],
                          [0., .7, 0.], [0., 8., 0.], [0., 0., 0.]], requires_grad=True)
        w = torch.zeros_like(v, requires_grad=True)
        cmd = torch.tensor([[[.5, 0., 0.], [.5, .35, .65], [.5, .35, .65]]]*2, requires_grad=True)
        alive = torch.tensor([[1., 1., 1.], [1., 0., 1.]], requires_grad=True)
        out = command_error((None, rot, v, w), cmd, alive, torch.tensor([True, True, False]))
        torch.testing.assert_close(out, torch.tensor([0., 1., 0.]))
        out.sum().backward()
        self.assertLess(v.grad[1, 1], 0)
        self.assertGreater(v.grad[1, 0], 0)
        self.assertLess(w.grad[1, 2], 0)
        self.assertEqual(v.grad[[0, 2, 3, 4, 5]].count_nonzero(), 0)
        self.assertIsNone(cmd.grad)
        self.assertIsNone(alive.grad)

