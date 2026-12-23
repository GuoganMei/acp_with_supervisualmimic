"""CPU playback parity and force-centroid checks on a real clip pair."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from acp_play import Player, Tracker, prediction_weights
from acp_panel import TerrainPanel
from partymimic.mdp import MDP


class ACPPanel(unittest.TestCase):
    def test_dagger_direct_policy_switch_at_current_state(self):
        from partymimic.acp import chair, dagger
        from partymimic.acp.svm_goal import svm_goal
        pair = dagger.DaggerTracker(student_rl=True).eval()
        cfg = dict(robot="t3_27dof", acp=True, hist=5, goal_frames=10, acp_command="goal_xy",
                   acp_dagger="rl", acp_terrain_goal="final")
        ck = dict(iteration=2, pi=pair.state_dict(), args=cfg)
        dagger.export_policies(ck)
        with tempfile.TemporaryDirectory() as folder, torch.inference_mode():
            args = SimpleNamespace(ckpt=Path(folder)/"test.pt", clips=chair.builtin()[0],
                                   terrain="sit", clip=None, start_frame=0)
            torch.save(ck, args.ckpt)
            p = Player(args)
            self.assertEqual(p.encoder, "contact")
            for policy in ("contact", "reference", "contact"):
                f, state, target = p.f, p.state(), np.array([.83, .13])
                p.select_encoder(policy)
                self.assertTrue(p.accepts_goal)
                self.assertTrue(p.step(target))
                self.assertEqual(p.f, f + 1)
                cmd = torch.as_tensor(p.command, dtype=torch.float32)[None]
                if policy == "reference":
                    goal = svm_goal(p.motion, torch.tensor([f]), state)
                    expected = pair.teacher(p.history[None], goal, cmd)
                else:
                    expected = pair.student(p.history[None], state, p.scene_box, *p.labels.targets([f]), cmd)
                np.testing.assert_allclose(p.prev, expected[0].clamp(-20, 20).numpy(), atol=1e-6)
            del ck["acp_teacher"]
            torch.save(ck, args.ckpt)
            student = Player(args)
            self.assertTrue(student.step())
            with self.assertRaisesRegex(ValueError, "no reference"):
                student.select_encoder("reference")

    def test_policy_button_only_for_paired_dagger_checkpoint(self):
        panel = TerrainPanel(stairs=True, sit=True)
        panel.width, panel.height = panel.WIDTH, panel.HEIGHT
        with patch("acp_panel.gl.get_window_size", return_value=(1460, 920)), \
             patch("acp_panel.gl.get_framebuffer_size", return_value=(1460, 920)), \
             patch("acp_panel.gl.get_cursor_pos") as cursor:
            for dagger, dual in ((True, True), (False, True), (True, False)):
                panel.paint(0, (True,)*4, "contact", dual, True, False, False, (True,)*4,
                            goal_mode="recorded", dagger=dagger)
                cursor.return_value = (100, 335)
                self.assertEqual(panel.hit(None), "policy" if dagger and dual else -1)

    def test_prediction_controls_and_record_button_on_scaled_panel(self):
        for ready in (None, False, True):
            panel = TerrainPanel(stairs=True, sit=True, recording=("test", 5), prediction=ready)
            panel.width, panel.height = 2 * panel.WIDTH, 2 * panel.HEIGHT
            params = (0, (True,)*4, "contact", False, True, False, False, (True,)*4)
            off = panel.paint(*params)
            on = panel.paint(*params, prediction_mask=3)
            self.assertEqual(off.tobytes() != on.tobytes(), ready is True)
            with patch("acp_panel.gl.get_window_size", return_value=(1460, 920)), \
                 patch("acp_panel.gl.get_framebuffer_size", return_value=(2920, 1840)), \
                 patch("acp_panel.gl.get_cursor_pos") as cursor:
                for x, y, bits in ((88, 623, 3), (90, 658, 1), (150, 658, 2)):
                    cursor.return_value = (x, y)
                    self.assertEqual(panel.hit(None), ("prediction", bits) if ready else -1)
                cursor.return_value = (60, 586)
                self.assertEqual(panel.hit(None), "scan")
                cursor.return_value = (60, 685 + panel.prediction_height)
                self.assertEqual(panel.hit(None), "record")

    def test_forecast_matches_current_action_features_and_is_display_only(self):
        from partymimic.acp import chair
        from partymimic.acp.future_motion import FutureMotion
        with tempfile.TemporaryDirectory() as folder:
            ckpt = Path(folder)/"test.pt"
            cfg = dict(robot="t3_27dof", acp=True, hist=5, acp_command="goal_xy",
                       acp_future_weight=.1, acp_terrain_goal="final", iterations=10)
            ck = dict(iteration=2, pi=Tracker(command_dim=2).state_dict(), args=cfg)
            args = SimpleNamespace(ckpt=ckpt, clips=chair.builtin()[0], terrain="sit", clip=None, start_frame=0)
            torch.save(ck, ckpt)
            control = Player(args)
            control.toggle_prediction()
            self.assertEqual(control.prediction_mask, 0)
            self.assertFalse(control.forecast())
            args.show_prediction = True
            with self.assertRaisesRegex(ValueError, "acp_future"):
                Player(args)
            args.show_prediction = False
            torch.save(dict(ck, acp_future=FutureMotion(torch.zeros(27)).state_dict()), ckpt)
            p = Player(args)
            self.assertFalse(p.forecast())
            p.toggle_prediction()
            self.assertEqual(p.prediction_mask, 3)
            for step in range(3):
                if step:
                    for player in (p, control):
                        player.cycle_goal()
                        player.goal_world[:] = (.5, -.4)
                initial = p.data.qpos.copy()
                history = p.history
                with patch.object(p.actor, "contact_features", wraps=p.actor.contact_features) as features:
                    predicted = p.forecast()
                    self.assertEqual([i for i, _, _ in predicted], [0, 1])
                    self.assertIs(p.history, history)
                    np.testing.assert_array_equal(p.data.qpos, initial)
                    self.assertEqual(p.f, step)
                    for player in (p, control):
                        player.step(None if player.goal_mode == "recorded" else player.goal_world)
                    self.assertEqual(features.call_count, 2)
                    torch.testing.assert_close(features.call_args_list[0].args, features.call_args_list[1].args)
                np.testing.assert_array_equal(p.data.qpos, control.data.qpos)
                np.testing.assert_array_equal(p.data.qvel, control.data.qvel)
                np.testing.assert_array_equal(p.data.ctrl, control.data.ctrl)
            p.toggle_prediction(1)
            self.assertEqual([i for i, _, _ in p.forecast()], [1])
            p.reset(0)
            p.toggle_prediction(2)
            self.assertFalse(p.forecast())
            p.toggle_prediction(1)
            self.assertEqual([i for i, _, _ in p.forecast()], [0])
            p.toggle_prediction()
            self.assertFalse(p.forecast())

    def test_legacy_forecast_requires_identical_policy_and_iteration(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"ckpt_000010.pt"
            ck = dict(iteration=10, pi={"x": torch.ones(1)}, args={"iterations": 10})
            last = path.with_name("last.pt")
            self.assertIsNone(prediction_weights(ck, path))
            last.write_bytes(b"")
            self.assertIsNone(prediction_weights(ck, path))
            for changes in ({"iteration": 9}, {"pi": {"x": torch.zeros(1)}}, {"pi": {}}, {}):
                torch.save(dict(ck, acp_future={"readout": 5}, **changes), last)
                self.assertEqual(prediction_weights(ck, path), None if changes else {"readout": 5})
            self.assertIsNone(prediction_weights(dict(ck, iteration=4), path))

    def test_single_tracker_and_descent_presets(self):
        import json
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ckpt = root / "test.pt"
            torch.save(dict(iteration=50, pi=Tracker(command_dim=2).state_dict(), args=dict(
                robot="t3_27dof", acp=True, acp_command="goal_xy", hist=5, acp_future_weight=.1)), ckpt)
            boxes = {}
            for direction in ("down", "up"):
                for size in (5, 6, 7):
                    name = f"stairs_{direction}__fixture_{size}"
                    boxes[name] = [[0., .2*i, .07*i, .5, .1, .07*i, 0.] for i in range(1, size+1)]
                    (root / (name+".npz")).touch()
            (root/"terrain.json").write_text(json.dumps(boxes))
            with patch.object(Player, "load"):
                p = Player(SimpleNamespace(ckpt=ckpt, clips=root, terrain="stairs_down", clip=None, start_frame=0))
            self.assertEqual((p.box, p.index, p.down_start, p.reference_frames), (2, 3, 3, 0))
            self.assertIn("Future", p.variant_label)
            self.assertEqual(p.stair_presets[0][-1][0], 1)
            self.assertEqual(p.stair_presets[1][-1][0], 4)
            p.name = p.clips[2][p.index]
            p.stair_info = (3, 5, 14., 20.)
            panel = TerrainPanel(stairs=True, sit=True)
            panel.paint(2, (True,)*4, "contact", False, False, False, False, (True,)*4,
                        p.stair_info, p.stair_presets[1], down_start=p.down_start)
            self.assertEqual([i for i, _ in panel.stair_buttons[:6]], list(range(6)))
            self.assertIn("stairs_down", panel.video_segment(p)[1])
            with self.assertRaisesRegex(ValueError, "no reference"):
                p.select_encoder("reference")

    def test_goal_eval_frame_and_seed(self):
        from partymimic.acp.goals import Goals, goal_command
        from partymimic.acp.planner import scan, scan_grid
        from scripts.eval_acp_goals import aligned, scenarios

        def pose(yaw):
            c, s = yaw.cos(), yaw.sin()
            return (torch.tensor([[0., 0., .84]]),
                    torch.tensor([[[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]]))

        # Changing world axes for the CPU evaluator must leave both observations unchanged.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2719)
            g = Goals(60, "cpu")
            g.level.fill_(9)
            boxes, route, heading = g.draw()
            for index in (3, 5):
                world, target, yaw = boxes[index], route[index], heading[index]
                # Include the front face in the robot's scan.
                shift = world[0, 0].item() - world[0, 3].item() - .4
                world[:, 0] -= shift
                target[0] -= shift
                local, dest, angle = aligned(world, target, yaw)
                before, after = pose(yaw), pose(angle)
                actual = scan(before, world[None], scan_grid())
                self.assertGreater(actual.max() - actual.min(), .1)
                torch.testing.assert_close(actual, scan(after, local[None], scan_grid()))
                torch.testing.assert_close(goal_command(before, target[None]), goal_command(after, dest[None]))
        full = list(scenarios(range(10), 2719))
        self.assertEqual(len(full), 30)
        for reduced, complete in zip(scenarios([9], 2719), full[-3:]):
            self.assertEqual(reduced[0], 9)
            for a, b in zip(reduced, complete):
                np.testing.assert_array_equal(a, b)

    def test_goal_summary_distinguishes_reaching_and_staying(self):
        from scripts.eval_acp_goals import summarize
        trials = [
            dict(terrain="box", goal_tick=tick, finished=finish, passed=passed)
            for tick, finish, passed in [(None, False, False), (700, False, False),
                                         (512, True, False), (451, True, True)]
        ]
        result = summarize(trials)
        self.assertEqual(result["box"], dict(count=4, reached=3, finished=2, passed=1))
        self.assertEqual(result["stairs"], dict(count=0, reached=0, finished=0, passed=0))

    def test_planner_comparison_replaces_only_the_planner(self):
        from scripts.eval_acp_tasks import frozen_planner
        model = lambda: torch.nn.Linear(4, 2)
        with torch.random.fork_rng(devices=[]), tempfile.TemporaryDirectory() as folder:
            torch.manual_seed(51)
            p = SimpleNamespace(stage=3, actor=model(), planner=model(), robot=SimpleNamespace(name="t3_27dof"))
            tracker = {k: v.clone() for k, v in p.actor.state_dict().items()}
            other = model()
            ck = dict(iteration=8000, args=dict(acp=True, acp_stage=2, robot=p.robot.name),
                      acp_state=dict(eta_obs=1., eta_rew=1., updates=8190), planner=other.state_dict())
            path = Path(folder)/"ckpt_008000.pt"
            torch.save(ck, path)
            self.assertEqual(frozen_planner(p, None), {})
            meta = frozen_planner(p, path)
            self.assertEqual(meta["planner_iteration"], 8000)
            self.assertEqual(meta["ablation"], "stage3_tracker_stage2_planner")
            self.assertFalse(p.planner.training)
            self.assertTrue(all(not t.requires_grad for t in p.planner.parameters()))
            torch.testing.assert_close(p.planner.state_dict(), other.state_dict(), rtol=0, atol=0)
            torch.testing.assert_close(p.actor.state_dict(), tracker, rtol=0, atol=0)
            ck["acp_state"]["eta_rew"] = .9
            torch.save(ck, path)
            with self.assertRaisesRegex(ValueError, "handover"):
                frozen_planner(p, path)
            p.stage = 2
            with self.assertRaisesRegex(ValueError, "Stage 3"):
                frozen_planner(p, path)

    def test_planner_without_motion_files(self):
        from partymimic.acp.planner import ContactActor, Planner
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(5)
            actor, planner = ContactActor(), Planner()
            ck = dict(pi=actor.state_dict(), planner=planner.state_dict(), iteration=9000, args=dict(
                acp=True, robot="t3_27dof", acp_stage=2, acp_v5=True, log_dir="/jobs/acp_stage2_L/train"))
            args = SimpleNamespace(ckpt=Path("unused.pt"), acp_free=True, clips=None,
                                   terrain="flat", clip=None, start_frame=None)
            with patch("acp_play.torch.load", return_value=ck), patch("acp_play.MotionLib") as library:
                p = Player(args)
                self.assertEqual(p.encoder, "planner")
                pad = np.array([.57, -.14, .22])
                before = p.state()
                self.assertTrue(p.step(pad))
                np.testing.assert_array_equal(p.command, pad)
                with torch.no_grad():
                    expected, local = actor.act(planner, p.history[None], before, p.scene_box,
                                                torch.tensor(pad[None], dtype=torch.float32))
                np.testing.assert_allclose(p.prev, expected[0].clamp(-20, 20).numpy(), atol=1e-6)
                np.testing.assert_array_equal(p.plan_local, local[0].numpy())
                p.select_terrain(1)
                self.assertAlmostEqual(p.scene_box[0, 2].item() * 2, .58, places=5)
                p.select_terrain(2)
                self.assertEqual(p.name, "stairs_15")
                self.assertEqual(p.scene_box.shape, (1, 6, 7))
                panel = TerrainPanel(stairs=True, recording=(p.log_dir, p.iteration))
                panel.paint(p.box, (True,)*3, p.encoder, False, False, False, False,
                            (False, True, True, False), p.stair_info, p.stair_choices, p.free)
                self.assertEqual(len(panel.stair_buttons), 11)
                self.assertEqual(len(set(index for index, _ in panel.stair_buttons)), 11)
                self.assertIn("ACP_S2_ckpt_", panel.recorder.name)
                self.assertIsNone(p.motion)
                self.assertIsNone(p.labels)
                with self.assertRaises(ValueError):
                    p.select_encoder("reference")
                args.terrain = "course"
                course = Player(args)
                self.assertTrue(course.combined)
                self.assertEqual(len(course.pose), 1351)
                self.assertEqual(course.scene_box.shape, (1, 7, 7))
                np.testing.assert_allclose(course.scene_box[0, 0, :3], course.data.mocap_pos[0], atol=1e-6)
                self.assertAlmostEqual(float(course.scene_box[0, 1, 0]-course.scene_box[0, 1, 3]), 5.65, places=5)
                self.assertTrue(course.step())
                course.select_terrain(0)
                self.assertFalse(course.combined)
                self.assertTrue(course.data.mocap_pos[0, 2] < -9)
                course.select_terrain(2)
                self.assertFalse(course.combined)
                self.assertEqual(course.f, 0)
                self.assertEqual(course.scene_box.shape, (1, 6, 7))
                self.assertAlmostEqual(float(course.scene_box[0, 0, 0]), 1.8, places=5)
                panel = TerrainPanel(stairs=True, sit=True, mixed=True)
                self.assertEqual([i for i, _ in panel.BUTTONS], list(range(5)))
                for kind, count in ((3, 6), (4, 13), (2, 6)):
                    course.select_terrain(kind)
                    self.assertTrue(course.data.mocap_pos[0, 2] < -9)
                    self.assertEqual(course.scene_box.shape, (1, count, 7))
                    for i, box in enumerate(course.scene_box[0].numpy()):
                        geom = course.model.geom(f"step_{i}")
                        np.testing.assert_allclose(geom.pos, box[:3], atol=1e-6)
                        np.testing.assert_allclose(geom.size, box[3:6], atol=1e-6)
                    self.assertTrue(course.step())
                    panel.paint(kind, (True,)*5, course.encoder, False, False, False, True,
                                (False, True, True, False), course.stair_info, course.stair_choices, True)
                course.select_terrain(4)
                # Cruise must release before the summit chair. Manual input stays live.
                course.f = 100
                course.data.qpos[:3] = [16., 0., 1.74]
                self.assertTrue(course.step())
                np.testing.assert_array_equal(course.command, np.zeros(3))
                self.assertTrue(course.step(pad))
                np.testing.assert_array_equal(course.command, pad)
                course.cycle_terrain()
                self.assertEqual(course.box, 0)
                library.assert_not_called()

    def test_mixed_pyramid_supports_and_scan(self):
        import mujoco as mj
        from partymimic.acp.planner import ContactActor, Planner, scan

        with torch.random.fork_rng(devices=[]):
            ck = dict(pi=ContactActor(2).state_dict(), planner=Planner(2).state_dict(), iteration=0,
                      args=dict(acp=True, robot="t3_27dof", acp_stage=2, acp_command="goal_xy", acp_v5=True))
            args = SimpleNamespace(ckpt=Path("unused.pt"), acp_free=True, clips=None, terrain="mixed",
                                   clip=None, start_frame=None, acp_goal_input="mouse")
            with patch("acp_play.torch.load", return_value=ck):
                p = Player(args)
        self.assertEqual(p.name, "mixed")
        self.assertIsNone(p.motion)
        boxes = p.scene_box[0].numpy()
        self.assertEqual(len(boxes), 13)  # obstacle, six risers, six chair parts
        np.testing.assert_allclose(boxes[0], [4., 0., .29, .4575, .8, .29, 0.])
        np.testing.assert_allclose(boxes[6], [16.5, 0., 1.1, 5., 5., .10, 0.])
        np.testing.assert_allclose(boxes[7, :2], boxes[6, :2])
        np.testing.assert_allclose(boxes[8:12, 2] - boxes[8:12, 5], 1.20, atol=1e-6)
        self.assertGreater(boxes[-1, 0], boxes[7, 0])  # backrest faces away from the approach

        # Sample every face, the approach and both elevated chair surfaces.
        samples = [(4., 0., .58), (7., 0., 0.), (16.5, 0., 1.582), (16.678, 0., 1.987)]
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            for i in range(7):
                r = 6.65 - .30*i
                samples.append((16.5 + dx*r, dy*r, .20*i))
            samples.append((16.5 + dx*4., dy*4., 1.20))
        points = torch.tensor(samples, dtype=torch.float32)
        heights = scan((torch.zeros(1, 3), torch.eye(3)[None]), p.scene_box, points[:, :2])
        torch.testing.assert_close(heights[0], points[:, 2], atol=1e-6, rtol=0)
        for x, y, expected in samples:
            distance = mj.mj_ray(p.model, p.data, np.array([x, y, 3.]), np.array([0., 0., -1.]),
                                 None, True, -1, None)
            self.assertAlmostEqual(3. - distance, expected, places=6)
        self.assertTrue(p.step([16.5, 0.]))
        np.testing.assert_allclose(p.goal_world, [16.5, 0.])

    def test_recording_controls_and_segments(self):
        p = SimpleNamespace(box=2, encoder="reference")
        panel = TerrainPanel(stairs=True, recording=("/jobs/acp_stage1_L_svmroot/train", 6000))
        panel.width, panel.height = 512, 1500
        with patch("acp_panel.gl.get_window_size", return_value=(1460, 820)), \
             patch("acp_panel.gl.get_framebuffer_size", return_value=(2920, 1640)), \
             patch("acp_panel.gl.get_cursor_pos", return_value=(110, 685)):
            self.assertEqual(panel.hit(None), "record")
        rec = panel.recorder
        with patch.object(rec, "capture") as capture:
            panel.toggle_recording(p)
            self.assertTrue(rec.path.name.startswith("ACP_L_ckpt_006000_reference_stairs_"))
            panel.capture(None, None, None)
            capture.assert_not_called()
            panel.capture_pending = True
            panel.capture(p, None, None)
            panel.capture(p, None, None)
            self.assertEqual(capture.call_count, 1)
            p.encoder = "contact"
            panel.capture_pending = True
            panel.capture(p, None, None)
            self.assertIn("_contact_stairs_", rec.path.name)
            p.box = 0
            panel.capture_pending = True
            panel.capture(p, None, None)
            self.assertIn("_contact_flat_", rec.path.name)
            panel.toggle_recording(p)
            self.assertFalse(rec.active)

    def test_scaled_buttons_and_scene(self):
        panel = TerrainPanel()
        panel.width, panel.height = 512, 1288
        with patch("acp_panel.gl.get_window_size", return_value=(1460, 820)), \
             patch("acp_panel.gl.get_framebuffer_size", return_value=(2920, 1640)), \
             patch("acp_panel.gl.get_cursor_pos") as cursor:
            for pos, expected in [((80, 136), 0), ((80, 204), 1), ((80, 420), -1), ((320, 140), None)]:
                cursor.return_value = pos
                self.assertEqual(panel.hit(None), expected)


@unittest.skipUnless(os.getenv("PM_ACP_TEST_DIR"), "requires flat and box58 MM clips")
class ACPPlay(unittest.TestCase):
    def test_terrain_switch_and_restore(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "example.pt"
            actor = Tracker(reference_dim=690)
            torch.save(dict(pi=actor.state_dict(), iteration=0, args=dict(
                acp=True, robot="t3_27dof", acp_dual_encoder=True, goal_frames=10)), path)
            p = Player(SimpleNamespace(ckpt=path, clips=Path(os.environ["PM_ACP_TEST_DIR"]),
                                       terrain="flat", clip=None, start_frame=12, acp_encoder="reference"))
        p.step()
        name = p.name
        p.select_terrain(0)
        self.assertEqual(p.f, 13)
        p.select_terrain(1)
        self.assertTrue(p.box)
        self.assertAlmostEqual(float(p.scene_box[0, 2]), .29, places=5)
        self.assertIsNone(p.history)
        self.assertFalse(p.load_n.any())
        p.index = len(p.clips[1]) - 1
        p.load()
        box_name = p.name
        p.select_terrain(0)
        self.assertEqual((p.name, p.f, p.encoder), (name, 12, "reference"))
        self.assertLess(float(p.scene_box[0, 2]), -9.)
        p.select_terrain(1)
        self.assertEqual((p.name, p.encoder), (box_name, "reference"))

    def test_dual_encoder_play_switch(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "example.pt"
            actor = Tracker(reference_dim=690)
            torch.save(dict(pi=actor.state_dict(), iteration=0, args=dict(
                acp=True, robot="t3_27dof", acp_dual_encoder=True, goal_frames=10)), path)
            player = Player(SimpleNamespace(ckpt=path, clips=Path(os.environ["PM_ACP_TEST_DIR"]),
                                            terrain="box58", clip=None, start_frame=None))
        for box in (1, 0):
            player.box = box
            player.load()
            cmd = np.array([.56, -.22, .15], dtype=np.float32)
            for encoder in ("contact", "reference", "contact"):
                q = player.data.qpos.copy()
                history = player.history
                frame = player.f
                state = player.state()
                player.select_encoder(encoder)
                np.testing.assert_array_equal(q, player.data.qpos)
                self.assertIs(history, player.history)
                self.assertEqual(frame, player.f)
                self.assertTrue(player.step(cmd))
                np.testing.assert_array_equal(cmd, player.command)
                command = torch.from_numpy(cmd)[None]
                idx = torch.tensor([frame])
                with torch.no_grad():
                    if encoder == "reference":
                        expected = actor.reference_action(player.history[None], player.motion.goal(idx, 10), command)
                    else:
                        expected = actor(player.history[None], state, player.scene_box, *player.labels.targets(idx), command)
                np.testing.assert_allclose(player.prev, expected[0].numpy(), atol=1e-6)

    def test_inputs_and_load(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "example.pt"
            actor = Tracker()
            torch.save(dict(pi=actor.state_dict(), iteration=0, args=dict(acp=True, robot="t3_27dof")), path)
            player = Player(SimpleNamespace(ckpt=path, clips=Path(os.environ["PM_ACP_TEST_DIR"]),
                                            terrain="box58", clip=None, start_frame=None))
        for box in (1, 0):
            player.box = box
            player.load()
            f = player.first
            player.reset(f)
            motion = player.motion
            q0 = torch.tensor(player.q0, dtype=torch.float32)
            mdp = MDP(player.kin, motion, q0, 28, player.robot.sensing, proprio_only=True)
            idx = torch.tensor([f])
            state = motion.ref_state(idx)
            obs = mdp.obs(state, torch.zeros((1,27)), torch.zeros((1,28)), idx)
            history = obs[:,None].expand(-1,5,-1)
            cmd = torch.tensor([[.56,-.22,.15]])
            action = actor(history, state, motion.terrain_boxes[:,0], *player.labels.targets(idx), cmd)
            self.assertTrue(player.step(cmd[0].numpy()))
            torch.testing.assert_close(player.history, history[0], atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(player.prev, action.detach()[0].numpy(), atol=1e-5)
            player.reset(f)
            player.data.qpos[2] -= .035
            player.step()
            target, active, real, error = player.compare()
            self.assertEqual(player.f, f+1)
            self.assertTrue(np.isfinite(error).all())
            self.assertTrue(real[4:6].any() if box else real[:2].any())
            self.assertTrue(np.allclose(player.actual[~(player.load_n > 0)], 0))
            np.testing.assert_array_equal(active, player.labels.active[f+1].numpy())
            np.testing.assert_allclose(target, player.labels.xyz[f+1].numpy())
            player.reset(f)
            self.assertFalse(player.compare()[2].any())
            self.assertIsNone(player.history)


class GoalControls(unittest.TestCase):
    def test_pad_moves_world_point_no_yaw(self):
        p = Player.__new__(Player)
        p.free, p.goal_mode = True, "pad"
        p.goal_world = np.array([1., 2.])
        p.state = lambda: (torch.tensor([[1., 2., .8]]),
                           torch.tensor([[[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]]))
        p.move_goal((0., 1., .9, .1))
        np.testing.assert_allclose(p.goal_world, [1., 2.03])
        p.move_goal((0., 0., -1., .8))
        np.testing.assert_allclose(p.goal_world, [1., 2.03])
        np.testing.assert_allclose(p.xy_input(p.state(), p.goal_world), [.06, 0.], atol=1e-6)
        p.free = False
        np.testing.assert_allclose(p.xy_input(p.state(), p.goal_world), [.1, 0.], atol=1e-6)
        with self.assertRaises(ValueError):
            p.xy_input(p.state(), [1., 2., .5])
        p.cycle_goal()
        self.assertEqual(p.goal_mode, "mouse")
        p.motion = SimpleNamespace(goal_xy_w=torch.tensor([[4., 2.]]))
        p.f = 0
        p.cycle_goal()
        self.assertEqual(p.goal_mode, "recorded")
        np.testing.assert_array_equal(p.goal_world, [4., 2.])

    def test_pick_with_panel_and_high_dpi(self):
        import acp_play as ui
        model = SimpleNamespace(geom_type=[ui.mj.mjtGeom.mjGEOM_PLANE, ui.mj.mjtGeom.mjGEOM_BOX],
                                geom=lambda name: SimpleNamespace(id=2))
        d = SimpleNamespace(window=None, model=model, data=None, opt=None, scene=None)
        panel = SimpleNamespace(width=400)
        selected = [0]

        def hit(model, data, opt, aspect, u, v, scene, point, geom, flex, skin):
            np.testing.assert_allclose([aspect, u, v], [1.6, .5, .75])
            geom[:] = selected[0]
            point[:] = [4., -2., .58]
            return 1

        with (patch.object(ui.gl, "get_window_size", return_value=(1000, 500)),
              patch.object(ui.gl, "get_framebuffer_size", return_value=(2000, 1000)),
              patch.object(ui.gl, "get_cursor_pos", return_value=(600, 125)),
              patch.object(ui.mj, "mjv_select", side_effect=hit)):
            np.testing.assert_array_equal(ui.pick_goal(d, panel), [4., -2.])
            selected[0] = 1
            self.assertIsNone(ui.pick_goal(d, panel))

    def test_on_and_off_screen_goal(self):
        import acp_play as ui
        cam = SimpleNamespace(pos=np.zeros(3), forward=np.array([0., 1., 0.]), up=np.array([0., 0., 1.]),
                              frustum_near=.01, frustum_top=.005, frustum_bottom=-.005)
        rect = ui.mj.MjrRect(200, 0, 800, 500)
        for x, expected in ((0., 600), (12., 968), (-12., 232)):
            with (patch.object(ui.mj, "mjv_averageCamera", return_value=cam),
                  patch.object(ui.mj, "mjr_rectangle") as draw):
                ui.goal_indicator(SimpleNamespace(camera=[]), rect, np.array([x, 1., 0.]))
                xs = [call.args[0].left for call in draw.call_args_list]
                self.assertGreater(len(xs), 0)
                self.assertTrue(all(abs(pixel-expected) <= 15 for pixel in xs))
