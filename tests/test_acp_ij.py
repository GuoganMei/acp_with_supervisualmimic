import unittest

import torch

from partymimic.acp.v5 import V5Tracker


class ReferenceContacts(unittest.TestCase):
    def test_h_initialization_and_joint_rollout(self):
        with torch.random.fork_rng():
            torch.manual_seed(0)
            baseline = V5Tracker()
            baseline_rng = torch.random.get_rng_state()
            torch.manual_seed(0)
            conditioned = V5Tracker(reference_contacts=True)
            torch.testing.assert_close(baseline_rng, torch.random.get_rng_state())

        for name, param in conditioned.named_parameters():
            original = dict(baseline.named_parameters())[name]
            if name == "enc.0.weight":
                torch.testing.assert_close(original, param[:, :690])
                self.assertEqual(param[:, 690:].count_nonzero(), 0)
            else:
                torch.testing.assert_close(original, param)
        n = 4
        history = torch.randn(n, 10, 87)
        goal = torch.randn(n, 690)
        cmd = torch.randn(n, 3)
        state = (torch.zeros(n, 3), torch.eye(3).repeat(n, 1, 1))
        box = torch.tensor([[0., 0., -10., .8, .8, .2, 0.]]).expand(n, -1)
        xyz = torch.randn(n, 9, 3) * .1
        use_reference = torch.arange(n) % 2 == 0
        valid = torch.ones(n, 9, dtype=torch.bool)
        inputs = (history, state, box, xyz, valid, cmd)
        _, plan, _ = conditioned.inputs(state, box, xyz, valid, cmd)
        plain, _ = baseline.mixed(*inputs, baseline.encode(goal), use_reference)
        extra, align = conditioned.mixed(*inputs, goal, use_reference, align=True)
        torch.testing.assert_close(plain, extra, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(extra[use_reference], conditioned.reference_action(
            history, goal, cmd, plan=plan)[use_reference])
        torch.testing.assert_close(extra[~use_reference], conditioned(*inputs)[~use_reference])
        extra.square().sum().backward()
        added_grad = conditioned.enc[0].weight.grad[:, 690:]
        self.assertTrue(torch.isfinite(added_grad).all() and added_grad.norm() > 0)
        self.assertEqual(align[use_reference].count_nonzero(), 0)
        conditioned.zero_grad(set_to_none=True)
        align.sum().backward()
        self.assertIsNone(conditioned.enc[0].weight.grad)
        self.assertTrue(conditioned.contact_encoder[0].weight.grad.norm() > 0)

        with torch.no_grad():
            conditioned.enc[0].weight[:, 690:].fill_(.1)
            shifted, _ = conditioned.mixed(history, state, box, xyz + .14, valid, cmd, goal, use_reference)
            self.assertGreater((shifted[use_reference] - extra[use_reference]).abs().max().item(), 0.)
            invalid = torch.zeros_like(valid)
            missing, _ = conditioned.mixed(history, state, box, xyz, invalid, cmd, goal, use_reference)
            missing_shifted, _ = conditioned.mixed(history, state, box, xyz + 5, invalid, cmd, goal, use_reference)
            torch.testing.assert_close(missing, missing_shifted)


if __name__ == "__main__":
    unittest.main()
