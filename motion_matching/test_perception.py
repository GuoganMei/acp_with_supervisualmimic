import struct
import unittest

import numpy as np

import play
from play_world import World


class PerceptionTest(unittest.TestCase):
    def test_grid_rotation_reset_and_shift(self):
        world = World()
        world.configure("down15", (0, 0, 90))
        self.assertAlmostEqual(world.z, .9)
        packet = world.frame(True)
        grid = np.frombuffer(packet, "=f4", offset=3+struct.calcsize("=5d")).reshape(200, 200)
        self.assertAlmostEqual(grid[100, 100], 0)
        self.assertAlmostEqual(grid[55, 100], -.15)
        world.observe(np.array([.1, 0., np.nan, np.nan]))
        self.assertEqual(world.frame(False), b"")
        world.observe(np.array([.6, 0., np.nan, np.nan]))
        self.assertTrue(world.frame(False))
        self.assertEqual(world.frame(True), packet)

    @unittest.skipUnless(play.PERCEPTIVE.is_dir(), "run sync_perception.sh first")
    def test_geometry_changes_live_reference(self):
        model = play.mj.MjModel.from_xml_path(str(play.MJCF))
        world = World()
        with play.runtime(model, play.PERCEPTIVE, True, world) as world.native:
            for terrain, height in (("up15", 1.73), ("flat", .83), ("down15", .83)):
                world.configure(terrain, (0, 0, 0))
                for i in range(481):
                    pad = (0., .75 if i > 10 else 0., 0., 0., 0., 0., 0)
                    poses, _ = world.step(pad, reset=i == 0)
                    if not i:
                        self.assertAlmostEqual(poses[0, 2], world.z+.83, delta=.05)
                self.assertGreater(poses[0, 0], 4.)
                self.assertAlmostEqual(poses[0, 2], height, delta=.07)
            world.configure("flat", (2, -1, 90))
            pose = world.step(play.NEUTRAL, True)[0][0]
            np.testing.assert_allclose(pose[:2], [2, -1], atol=.01)
            self.assertGreater(pose[6], .6)
