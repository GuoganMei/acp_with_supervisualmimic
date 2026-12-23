"""Ground slip and gait metrics must not turn pressure changes into motion."""
import unittest
import numpy as np
from scripts.acp_gait import slip_speed, sustained
from partymimic.motion import CONTROL_DT


class GaitTests(unittest.TestCase):
    def test_material_point(self):
        p = np.zeros((3, 2, 3))
        r = np.broadcast_to(np.eye(3), (3, 2, 3, 3)).copy()
        center = np.array([[[.1,0.,0.]], [[0.,0.,0.]], [[-.1,0.,0.]]])
        center = np.repeat(center, 2, axis=1)
        np.testing.assert_allclose(slip_speed(p, r, center), 0.)
        p[1:, 1, 0] += CONTROL_DT*.25
        np.testing.assert_allclose(slip_speed(p, r, center), [[0.,.25],[0.,0.]])
        # Rotate around the loaded toe. The ankle moves, the toe stays planted.
        p[1, 0] = [.1, -.1, 0.]
        r[1, 0] = [[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]
        center[:, 0] = [.1,0.,0.]
        np.testing.assert_allclose(slip_speed(p, r, center)[:, 0], 0., atol=1e-9)

    def test_initial_load_short_contact_and_threshold(self):
        loads = np.ones((25, 2))
        loads[:10, 0] = 20
        loads[:9, 1] = 5
        loads[15:, 1] = 4
        active, (tick, side) = sustained(loads)
        np.testing.assert_array_equal(active.sum(0), [10, 10])
        np.testing.assert_array_equal(tick + 1, [15])
        np.testing.assert_array_equal(side, [1])
