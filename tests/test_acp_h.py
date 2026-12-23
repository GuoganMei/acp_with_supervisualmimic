import unittest

import torch

from partymimic.acp.v5 import V5Tracker
from partymimic.acp.stage1 import reference_lanes
from partymimic import terrain


class HTracker(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.net = V5Tracker()
        self.history = torch.randn(8, 10, 87, requires_grad=True)
        self.cmd = torch.randn(8, 3, requires_grad=True)
        self.goal = torch.randn(8, 690, requires_grad=True)
        self.state = torch.randn(8, 3, requires_grad=True), torch.eye(3).repeat(8, 1, 1)
        self.box = torch.tensor(terrain.PARK).repeat(8, 1)
        self.box[4:] = torch.tensor([.4, 0., .29, .5, .8, .29, 0.])
        self.xyz = torch.randn(8, 9, 3)*.12 + self.state[0].detach()[:, None]
        self.valid = torch.ones(8, 9, dtype=torch.bool)
        self.inputs = (self.history, self.state, self.box, self.xyz, self.valid, self.cmd)
        self.ref = reference_lanes(torch.arange(8))

    def test_inputs_and_routing(self):
        net = self.net
        self.assertEqual([net.enc[0].in_features, net.contact_encoder[0].in_features, net.dec[0].in_features],
                         [690, 963, 902])
        z = net.encode(self.goal)
        _, inputs = net.features(*self.inputs)
        self.assertTrue((z.abs() <= 1).all() and (net.encode_contact(inputs).abs() <= 1).all())
        torch.testing.assert_close(inputs[:, -3:], self.cmd)
        a, _ = net.mixed(*self.inputs, z, self.ref)
        torch.testing.assert_close(a[self.ref], net.reference_action(self.history, self.goal, -self.cmd)[self.ref])
        torch.testing.assert_close(a[~self.ref], net(*self.inputs)[~self.ref])
        grad, g = torch.autograd.grad(a.square().sum(), (self.cmd, self.goal))
        self.assertEqual(grad[self.ref].abs().max().item(), 0)
        self.assertEqual(g[~self.ref].abs().max().item(), 0)
        self.assertTrue((grad[~self.ref].abs() > 0).all())
        self.assertTrue((g[self.ref].abs().sum(-1) > 0).all())

    def test_alignment_gradient_isolation(self):
        net = self.net
        z = net.encode(self.goal)
        _, err = net.mixed(*self.inputs, z, self.ref, align=True)
        self.assertEqual(err[self.ref].abs().max().item(), 0)
        cost = err.sum() / (~self.ref).sum()
        _, inputs = net.features(*self.inputs)
        expected = (net.encode_contact(inputs)[~self.ref] - z[~self.ref]).square().mean()
        torch.testing.assert_close(cost, expected)
        cost.backward()
        for x in (self.cmd, self.history, self.state[0], self.goal, *net.enc.parameters(), *net.dec.parameters()):
            self.assertIsNone(x.grad)
        self.assertTrue(all(torch.isfinite(p.grad).all() and p.grad.norm() > 0 for p in net.contact_encoder.parameters()))
