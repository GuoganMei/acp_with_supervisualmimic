"""T3 ACP playback. Stage 2/3 use predicted plans at every control tick."""
import json
import pickle
import time
from pathlib import Path

import glfw as gl
import mujoco as mj
import numpy as np
import torch

if __package__:
    from .acp_chair import builtin_velocity
    from .acp_panel import TerrainPanel
    from .play_physics import build_model
    from .velocity_policy import pad_command
else:
    from acp_chair import builtin_velocity
    from acp_panel import TerrainPanel
    from play_physics import build_model
    from velocity_policy import pad_command

from partymimic.acp import chair
from partymimic.acp.commands import encode_xy, load_xy, width
from partymimic.acp.geometry import geom_groups
from partymimic.terrain import top
from partymimic.acp.labels import Labels
from partymimic.acp.stage1 import Tracker
from partymimic.env import DECIMATION
from partymimic.kinematics import Kinematics
from partymimic.motion import MotionLib
from partymimic.robot import get_robot
from partymimic.rotations import mat_to_6d, mat_to_quat, mm3, mv3, quat_to_mat, yaw_mat

NAMES = ("L foot", "R foot", "L knee", "R knee", "L hand", "R hand", "L elbow", "R elbow", "Pelvis")
REF, REAL, NEXT = (1., .49, .08, .8), (.08, .94, .97, 1.), (.9, .4, 1., .75)
FORECAST_COLORS = ((.23, .55, 1., .40), (1., .28, .48, .32))


def prediction_weights(ck, path):
    """Older runs only persisted the readout in the final full checkpoint."""
    if "acp_future" in ck:
        return ck["acp_future"]
    last = Path(path).with_name("last.pt")
    if Path(path) == last or not last.is_file() or ck["iteration"] != ck["args"].get("iterations"):
        return None
    try:
        full = torch.load(last, map_location="cpu", weights_only=True)
    except (OSError, EOFError, RuntimeError, pickle.UnpicklingError) as exc:
        print(f"Skipping unreadable optional prediction checkpoint {last}: {exc}", flush=True)
        return None
    if (not isinstance(full, dict) or full.get("iteration") != ck["iteration"]
            or not isinstance(full.get("pi"), dict) or full["pi"].keys() != ck["pi"].keys()
            or not all(torch.is_tensor(full["pi"][k]) and torch.equal(v, full["pi"][k])
                       for k, v in ck["pi"].items())):
        return None
    return full.get("acp_future")


def forces(model, data, groups, weight, moment, *, net=False):
    force = np.zeros(6)
    for j, con in enumerate(data.contact):
        a, b = groups[con.geom]
        site = max(a, b)
        if min(a, b) != -2 or site < 0:
            continue
        mj.mj_contactForce(model, data, j, force)
        z = (force[:3] @ con.frame.reshape(3, 3))[2] * (1 if a == -2 else -1)
        if net or z > 0:
            weight[site] += z
            moment[site, :3] += con.pos * abs(z)
            if net:
                moment[site, 3] += abs(z)


def chair_boxes(x, floor=0.):
    """Seat faces the approaching robot, 0.382 m above the local floor."""
    return [[x, 0., floor+.358, .2, .25, .024, 0.],
            *[[x+.178, y, floor+.386, .016, .016, .386, 0.] for y in (-.219, .219)],
            *[[x-.178, y, floor+.167, .016, .016, .167, 0.] for y in (-.219, .219)],
            [x+.178, 0., floor+.702, .017, .236, .085, 0.]]


PYRAMID_STEPS, PYRAMID_RISE, PYRAMID_TREAD = 6, .15, .30
PYRAMID_FRONT, PYRAMID_TOP_WIDTH = 10., 10.
PYRAMID_X = PYRAMID_FRONT + (PYRAMID_STEPS - 1)*PYRAMID_TREAD + PYRAMID_TOP_WIDTH/2


def mixed_boxes(stage=2):
    """One vault, a level approach, then four stair faces sharing a square summit."""
    boxes = [[4., 0., .29, .4575, .8, .29, 0.]]
    rise = .20 if stage == 2 else PYRAMID_RISE
    # Stack non-overlapping slabs. One solid per level also keeps corners seamless.
    for i in range(PYRAMID_STEPS):
        half = PYRAMID_TOP_WIDTH/2 + (PYRAMID_STEPS - 1 - i)*PYRAMID_TREAD
        z = (i + .5)*rise
        boxes.append([PYRAMID_X, 0., z, half, half, rise/2, 0.])
    return boxes + chair_boxes(PYRAMID_X, PYRAMID_STEPS*rise)


def color_mixed_scene(model):
    """Distinguish tread edges and the summit chair without adding collision geometry."""
    model.geom("step_0").rgba[:3] = (.64, .31, .085)
    for i in range(PYRAMID_STEPS):
        model.geom(f"step_{i+1}").rgba[:3] = (.31, .34, .37) if i % 2 else (.22, .26, .30)
    for i in range(len(chair.BOXES)):
        color = (.95, .35, .06) if i in (0, 5) else (.18, .24, .31)
        model.geom(f"step_{1+PYRAMID_STEPS+i}").rgba[:3] = color


def free_scenes(course=False):
    """Straight approaches, with the same geometry used by the physical solver and the scanner."""
    scenes = {"flat": [], "box58": [[2.1, 0., .29, .8, .4575, .29, -np.pi/2]]}
    for cm in range(10, 21):
        steps = []
        for i in range(6):
            half = .15 if i < 5 else 1.75
            z = (i+1) * cm / 200
            steps.append([1.65 + .30*i + half + (4. if course else 0.), 0., z, half, .75, z, 0.])
        scenes[f"stairs_{cm}"] = steps
    return scenes


class Player:
    def __init__(self, args):
        self.robot = r = get_robot("t3_27dof")
        self.kin = Kinematics(r, "cpu")
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
        if not ck["args"].get("acp") or ck["args"]["robot"] != r.name:
            raise ValueError("Expected a T3 ACP checkpoint")
        self.iteration = ck["iteration"]
        self.log_dir = ck["args"].get("log_dir") or str(args.ckpt)
        self.dagger = ck["args"].get("acp_dagger")
        self.teacher = None
        self.reference_frames = int(ck["args"]["goal_frames"]) if ck["args"].get("acp_dual_encoder") else 0
        self.reference_actual_root = ck["args"].get("acp_ref_actual_root", False)
        self.v5 = ck["args"].get("acp_v5", False)
        self.reference_contacts = ck["args"].get("acp_v5_ref_contacts", False)
        self.svm = ck["args"].get("acp_svm_goal", False)
        self.stage = ck["args"].get("acp_stage", 1)
        self.peak_support = self.stage > 1
        variant = ck["args"].get("acp_stage2_variant")
        self.variant_label = {"freeze_decoder": " A", "mixed": " B", "teacher": " C", "l_body": " D"}.get(variant, "")
        if "acp_latent_dim" in ck["args"]:
            label = str(self.log_dir).split("_acp_xy123_")[-1].split("_")[0]
            name = label if label in {f"G{i}" for i in range(1, 10)} else "XY"
            name = ck["args"].get("acp_h_study", name)
            self.variant_label = f" {name} z{ck['args']['acp_latent_dim']}"
        self.flat_no_contact = ck["args"].get("acp_flat_no_contact", False)
        if self.flat_no_contact:
            name = "G11" if ck["args"].get("acp_stage1_subset") == "flat_only" else "G10"
            self.variant_label = f" {name} z{ck['args'].get('acp_latent_dim', 32)}"
        self.planner = None
        self.free = getattr(args, "acp_free", False)
        self.course = args.terrain == "course"
        if self.course and not self.free:
            raise ValueError("The continuous course requires --acp-free")
        self.speed = getattr(args, "speed", None)
        dim = width(ck["args"].get("acp_command", "velocity"))
        self.xy_goal = dim == 2
        if self.dagger:
            self.variant_label = " DAgger" + (" + MBRL" if self.dagger == "rl" else " only")
        elif self.xy_goal and self.stage == 1 and not self.v5 and not self.reference_frames:
            self.variant_label = " Single / Future" if ck["args"].get("acp_future_weight", 0) else " Single / Base"
        self.terrain_goal = ck["args"].get("acp_terrain_goal", "lookahead")
        self.seed = ck["args"].get("seed", 0)
        self.goal_mode = getattr(args, "acp_goal_input", None)
        if self.xy_goal:
            if self.speed is not None or (self.free and self.goal_mode == "recorded"):
                raise ValueError("XY checkpoints require XY input and recorded goals require clips")
            self.goal_mode = self.goal_mode or ("pad" if self.free else "recorded")
        elif self.goal_mode:
            raise ValueError("--acp-goal-input requires a goal_xy checkpoint")
        if self.free and self.stage == 1:
            raise ValueError("Stage 1 needs a reference contact plan")
        if self.stage in (2, 3):
            from partymimic.acp.planner import ContactActor, Planner
            forward = ck["args"].get("acp_forward_view", False)
            self.actor = ContactActor(dim, latent_dim=ck["args"].get("acp_latent_dim", 32), forward_view=forward).eval()
            self.planner = Planner(dim, forward_view=forward).eval()
            self.planner.load_state_dict(ck["planner"])
            self.reference_frames = 0
        elif self.dagger:
            from partymimic.acp.dagger import WIDTHS, ReferencePolicy
            if (self.dagger not in ("only", "rl") or not self.xy_goal or self.reference_frames
                    or self.v5 or ck["args"]["hist"] != 5 or ck["args"]["goal_frames"] != 10):
                raise ValueError("Expected direct ACP XY DAgger policies")
            self.actor = Tracker(command_dim=2, hidden=WIDTHS).eval()
            if "acp_teacher" in ck:
                self.teacher = ReferencePolicy().eval()
                self.teacher.load_state_dict(ck["acp_teacher"])
                self.reference_frames = 10
                self.svm = True
        elif self.v5:
            from partymimic.acp.v5 import V5Tracker
            if self.reference_frames != 10 or ck["args"]["hist"] != 10 or self.reference_actual_root:
                raise ValueError("Expected H's 10-frame V5 reference and proprioceptive history")
            self.actor = V5Tracker(command_dim=dim, svm=self.svm, reference_contacts=self.reference_contacts,
                                   latent_dim=ck["args"].get("acp_latent_dim", 32)).eval()
        else:
            self.actor = Tracker(self.reference_frames * (15 + 2 * r.num_joints), command_dim=dim).eval()
        self.history_frames = 10 if self.v5 else 5
        self.actor.load_state_dict(ck["pi"])
        self.encoder = "contact"
        self.select_encoder(getattr(args, "acp_encoder", "contact"))
        self.q0 = np.array(r.default_joint_pos_list())
        self.scale = np.array(r.action_scale_list())
        self.future_motion = None
        self.future_trained = bool(ck["args"].get("acp_future_weight", 0))
        self.prediction_mask = 0
        if self.future_trained:
            from partymimic.acp.future_motion import FutureMotion
            weights = prediction_weights(ck, args.ckpt)
            if weights is not None:
                self.future_motion = FutureMotion(torch.as_tensor(self.q0, dtype=torch.float32)).eval()
                self.future_motion.load_state_dict(weights)
                if not all(torch.isfinite(v).all() for v in weights.values()):
                    raise ValueError("Nonfinite ACP future-motion readout")
            else:
                print("This checkpoint lacks acp_future. Use the matching final last.pt to see predictions.", flush=True)
        if getattr(args, "show_prediction", False):
            if self.future_motion is None:
                raise ValueError("--show-prediction needs a Future checkpoint with acp_future weights")
            self.prediction_mask = 3
        self.root = args.clips
        self.mapping = free_scenes(self.course) if self.free else json.loads((self.root/"terrain.json").read_text())
        if self.free:
            self.mapping.update(sit_chair=chair_boxes(3.), mixed=mixed_boxes(self.stage))
            self.mapping[chair.TURN] = [list(b) for b in chair.BOXES]
        self.roots = {n: self.root for n in self.mapping if self.free or (self.root/(n+".npz")).is_file()}
        # Evaluation can still select the reference shipped with a historical run.
        # Never override an explicitly supplied clip, including a custom approach.
        self.dataset_chair = next((n for n in chair.VERSIONS if n in self.roots), None)
        self.builtin_chairs = set()
        if not self.free:
            for name in chair.VERSIONS:
                if name not in self.roots:
                    self.roots[name], self.mapping[name] = chair.builtin(name)
                    self.builtin_chairs.add(name)
        self.clips = [[] for _ in range(5 if self.free else 4)]
        def category(name):
            if self.free and name == "mixed":
                return 4
            return 3 if name in chair.VERSIONS else min(len(self.mapping[name]), 2)

        for n in sorted(self.roots):
            self.clips[category(n)].append(n)
        if self.xy_goal and not self.free:
            self.clips[0].sort(key=lambda name: name.startswith("mm__idle_"))
        # Start on ascents as before. From the first clip, '[' selects a real descent.
        self.clips[2].sort(key=lambda name: name.startswith("stairs_down__"))
        self.clips[3].sort(key=lambda name: name != chair.TURN)
        # Use paired motions and tread geometry from the selected dataset.
        steps, rises = {}, ({}, {})
        self.down_start = None
        for index, name in enumerate(self.clips[2]):
            boxes = self.mapping[name]
            count, rise = len(boxes), round(boxes[0][5] * 200)
            down = name.startswith("stairs_down__")
            if down and self.down_start is None:
                self.down_start = index
            steps.setdefault((down, count), (index, True, count, rise))
            if count == 6:
                rises[down].setdefault(rise, (index, False, count, rise))
        originals = [] if self.free else list(steps.values())
        if self.down_start is not None:
            originals = [steps[key] for key in sorted(steps)]
        self.stair_presets = [originals + [items[r] for r in sorted(items)[:12]] for items in rises]
        self.stair_choices = self.stair_presets[0]
        self.box = {"flat": 0, "stairs": 2, "stairs_down": 2, "course": 2, "sit": 3, "mixed": 4}.get(args.terrain, 1)
        self.index = 5 if self.free and self.box == 2 else 0
        if args.clip:
            self.box = category(args.clip)
            self.index = self.clips[self.box].index(args.clip)
        elif args.terrain == "stairs_down":
            if self.down_start is None:
                raise ValueError(f"No recorded stair descents in {self.root}")
            self.index = self.down_start
        if not self.clips[self.box]:
            raise ValueError(f"Missing ACP terrain {self.box} in {self.root}")
        self._steps = None
        self.default_start = args.start_frame
        self.load(args.start_frame)
        self.bookmarks = {}

    def select_terrain(self, box):
        """Restart the last selected clip for this terrain, retaining the active encoder."""
        if box not in range(len(self.clips)) or not self.clips[box]:
            return
        if self.course:
            # Keep the historical course for evaluation until a panel selection.
            self.course = False
            self.mapping.update(free_scenes())
        elif box == self.box:
            return
        self.bookmarks[self.box] = (self.index, self.start)
        self.box = box
        first = 5 if self.free and box == 2 else 0
        self.index, start = self.bookmarks.get(box, (first, 0 if box == 3 else self.default_start))
        self.load(start)

    def cycle_terrain(self):
        for step in range(1, len(self.clips)):
            option = (self.box + step) % len(self.clips)
            if self.clips[option]:
                self.select_terrain(option)
                break

    def select_encoder(self, encoder):
        if encoder == "reference" and not self.reference_frames:
            raise ValueError("This ACP checkpoint has no reference encoder")
        self.encoder = "planner" if self.planner is not None else encoder

    @property
    def accepts_goal(self):
        return self.encoder != "reference" or self.teacher is not None

    def load(self, start=None):
        names = self.clips[self.box]
        self.index %= len(names)
        self.name = names[self.index]
        self.stair_info = None
        if self.box == 2:
            boxes = self.mapping[self.name]
            self.stair_choices = self.stair_presets[self.name.startswith("stairs_down__")]
            self.stair_info = (self.index, len(boxes), 200*boxes[0][5], 200*boxes[0][3 if self.free else 4])
        self.root = self.roots[self.name]
        self.multi_box = self.box in (2, 3, 4)
        self.combined = self.course and self.box == 2
        steps = self.mapping[self.name] if self.multi_box else []
        if steps != self._steps:
            if any(abs(b[6]) > 1e-6 for b in steps):
                raise ValueError("Expected axis-aligned terrain boxes")
            self.model = build_model(self.robot, [(b[:3], b[3:6]) for b in steps], acp_box=True)
            if self.box == 4:
                color_mixed_scene(self.model)
            self.data = mj.MjData(self.model)
            self.groups = geom_groups(self.model)
            self._steps = steps
        if self.free:
            from partymimic.terrain import PARK
            from partymimic.acp.goals import STAND
            boxes = self.mapping[self.name]
            if self.combined:
                boxes = self.mapping["box58"] + boxes
            self.scene_box = torch.tensor([boxes if self.multi_box else boxes[0] if boxes else PARK],
                                          dtype=torch.float32)
            self.first = self.start = 0
            frames = 3001 if self.box == 4 else 1351 if self.combined else 751
            xy, yaw = (0., 0.), 0.
            if self.name == chair.TURN:
                # Match the approach pose without loading any reference or scripted command.
                xy = chair.START_XY
                dx, dy = np.subtract(boxes[0][:2], xy)
                yaw = np.arctan2(dy, dx)
            base = np.r_[xy, STAND+.005, np.cos(yaw/2), 0., 0., np.sin(yaw/2)]
            self.pose = np.broadcast_to(np.r_[base, self.q0], (frames, 34))
            self.motion = self.labels = None
            self.reset(0)
            return
        m = self.motion = MotionLib([str(self.root/(self.name+".npz"))], self.kin, "cpu", self.robot.load_motion)
        if self.reference_frames:
            m.set_interface("joint", self.robot.tracked_bodies, "none")
        m.set_terrain(str(self.root))
        if self.xy_goal:
            load_xy(m, self.root, self.seed, terrain_goal=self.terrain_goal)
        elif self.name in self.builtin_chairs:
            m.velocity_command = torch.from_numpy(builtin_velocity(self.name, m.num_frames))
        else:
            m.load_velocity_commands(str(self.root))
        self.labels = Labels(self.robot, m)
        if self.flat_no_contact:
            self.labels.disable_flat_plan(m)
        self.scene_box = m.terrain_boxes[:, :self.labels.box_count] if self.multi_box else m.terrain_boxes[:, 0]
        if self.box and not self.multi_box and not np.allclose(self.scene_box[0, 2:6], [.29,.8,.4575,.29]):
            raise ValueError("Expected V2 box geometry")
        self.pose = torch.cat((m.root_p, mat_to_quat(m.root_R), m.q), -1).numpy()
        self.first = int(self.labels.spans[0,0])
        self.start = start if start is not None else (0 if self.multi_box or self.planner is not None else max(0, self.first-100))
        self.reset(self.start)

    def reset(self, frame):
        if not 0 <= frame < len(self.pose)-1:
            raise ValueError(f"Start frame outside {self.name}")
        self.f = frame
        m, d = self.motion, self.data
        mj.mj_resetData(self.model, d)
        b = np.array([0,0,-10,0,0,0,0]) if self.multi_box else self.scene_box[0].numpy()
        if self.combined:
            b = np.asarray(self.mapping["box58"][0])
        d.mocap_pos[0] = b[:3]
        d.mocap_quat[0] = [np.cos(b[6]/2),0,0,np.sin(b[6]/2)]
        d.qpos[:] = self.pose[frame]
        if self.free:
            d.qvel[:] = 0.
            d.ctrl[:] = self.q0
        else:
            d.qvel[:] = np.r_[m.root_v[frame].numpy(), m.root_w_local[frame].numpy(), m.qd[frame].numpy()]
            d.ctrl[:] = m.q[frame].numpy()
        mj.mj_forward(self.model, d)
        self.prev = np.zeros(27)
        self.history = None
        self.load_n = np.zeros(9)
        self.actual = np.zeros((9,3))
        self.tick_load = np.zeros(9)
        self.tick_moment = np.zeros((9, 4))
        if self.xy_goal:
            self.goal_world = d.qpos[:2].copy()
            if self.goal_mode == "recorded":
                self.goal_world[:] = m.goal_xy_w[frame].numpy()
            self.command = self.xy_input(self.state(), self.goal_world)
        else:
            self.command = np.zeros(3) if self.free else m.velocity_command[frame].numpy()
        self.predicted = np.zeros((0, 3))
        self.plan_local = np.zeros((9, 3), dtype=np.float32)

    def xy_input(self, state, point):
        xy = np.asarray(point, dtype=np.float32)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError("Expected a finite world XY point")
        self.goal_world[:] = xy
        radius = .5 if self.free else .3
        return encode_xy(state, torch.from_numpy(xy)[None], radius)[0].numpy()

    def cycle_goal(self):
        modes = ("pad", "mouse") if self.free else ("pad", "mouse", "recorded")
        self.goal_mode = modes[(modes.index(self.goal_mode)+1) % len(modes)]
        if self.goal_mode == "recorded":
            self.goal_world[:] = self.motion.goal_xy_w[self.f].numpy()

    def move_goal(self, axes):
        # Only the point moves. Releasing the stick leaves it fixed in world space.
        right, forward = axes[:2]
        rotation = yaw_mat(self.state()[1])[0, :2, :2].numpy()
        self.goal_world += (.02 * 1.5) * (rotation @ np.array([forward, -right]))

    def state(self):
        q = torch.tensor(self.data.qpos[None, :7], dtype=torch.float32)
        return q[:, :3], quat_to_mat(q[:, 3:])

    def observation_history(self, state):
        d = self.data
        o = torch.tensor(np.r_[d.qpos[7:]-self.q0, d.qvel[6:], d.qvel[3:6], -state[1][0,2].numpy(),
                               self.prev], dtype=torch.float32)
        return o.repeat(self.history_frames, 1) if self.history is None else torch.cat((self.history[1:], o[None]))

    def toggle_prediction(self, bits=3):
        if self.future_motion is not None:
            self.prediction_mask = (0 if self.prediction_mask else 3) if bits == 3 else self.prediction_mask ^ bits

    @torch.inference_mode()
    def forecast(self):
        """Use the displayed state, even while paused. Do not advance policy history or the physics."""
        if not self.prediction_mask or self.future_motion is None:
            return ()
        state = self.state()
        target = (self.motion.goal_xy_w[self.f] if self.goal_mode == "recorded" else
                  torch.as_tensor(self.goal_world, dtype=torch.float32))
        cmd = encode_xy(state, target[None], .3)
        _, features = self.actor.contact_features(self.observation_history(state)[None], state, self.scene_box,
                                                   *self.labels.targets([self.f]), cmd)
        pose, velocity = self.future_motion.predict(self.actor, features, state)
        return [(i, pose[0, i].numpy(), velocity[0, i].numpy()) for i in range(2) if self.prediction_mask & (1 << i)]

    @torch.no_grad()
    def step(self, command=None):
        if self.f >= len(self.pose)-1 and not (self.free and command is not None):
            return False
        d = self.data
        state = self.state()
        self.history = self.observation_history(state)
        if self.free and command is None and not self.xy_goal:
            cruise = self.speed if self.speed is not None else (.85, .7, .7 if self.combined else .62, .55, .65)[self.box]
            # Release the open-loop stick before the landing edge or chair.
            limit = 8.65 if self.combined else (6., 4.25, 4.65, 2.45, PYRAMID_X - .55)[self.box]
            remaining = limit - d.qpos[0]
            if self.name == chair.TURN:
                seat = np.asarray(chair.BOXES[0][:2])
                approach = seat - chair.START_XY
                remaining = (seat - d.qpos[:2]) @ (approach / np.linalg.norm(approach)) - .55
            fraction = np.clip((self.f - 25) / 20, 0., 1.) * np.clip(remaining / .5, 0., 1.)
            command = np.array([cruise * fraction, 0., 0.])
        if self.xy_goal:
            if command is None:
                command = self.goal_world if self.free else self.motion.goal_xy_w[self.f].numpy()
            self.command = self.xy_input(state, command)
        else:
            self.command = self.motion.velocity_command[self.f].numpy() if command is None else command
            if np.shape(self.command) != (3,):
                raise ValueError("Expected a three-axis velocity command")
        cmd = torch.as_tensor(self.command, dtype=torch.float32)[None]
        if self.planner is not None:
            action, plan = self.actor.act(self.planner, self.history[None], state, self.scene_box, cmd)
            self.plan_local = plan[0].numpy()
            active = plan[0].ne(0).any(-1)
            self.predicted = (state[0] + plan[0, active] @ yaw_mat(state[1])[0].T).numpy()
        elif self.encoder == "reference":
            frame = torch.tensor([self.f])
            if self.svm:
                from partymimic.acp.svm_goal import svm_goal
                goal = svm_goal(self.motion, frame, state)
            else:
                goal = self.motion.goal(frame, self.reference_frames)
            if self.reference_actual_root:
                # F uses the simulated root for the pose block only. Keep the original
                # held-frame velocities and joint features, including at the clip end.
                fut = self.motion.future_frames(frame, self.reference_frames)
                rt = state[1].transpose(-1, -2)[:, None]
                pose = goal.view(1, self.reference_frames, -1)
                pose[..., :3] = mv3(rt, self.motion.root_p[fut] - state[0][:, None])
                pose[..., 3:9] = mat_to_6d(mm3(rt, self.motion.root_R[fut]))
            if self.teacher is not None:
                action = self.teacher(self.history[None], goal, cmd)
            elif self.reference_contacts:
                _, plan, _ = self.actor.inputs(state, self.scene_box, *self.labels.targets(frame), cmd)
                action = self.actor.reference_action(self.history[None], goal, cmd, plan=plan)
            else:
                action = self.actor.reference_action(self.history[None], goal, cmd)
        else:
            action = self.actor(self.history[None], state, self.scene_box, *self.labels.targets([self.f]), cmd)
        self.prev = action[0].clamp(-20,20).numpy()
        if not np.isfinite(self.prev).all():
            raise ValueError("Nonfinite ACP action")
        d.ctrl[:] = self.q0 + self.scale*self.prev
        self.load_n.fill(0)
        self.actual.fill(0)
        for _ in range(DECIMATION):
            mj.mj_step(self.model, d)
            if not self.peak_support:
                forces(self.model, d, self.groups, self.load_n, self.actual)
            else:
                # Match the training recorder's peak net |Fz| and simultaneous CoP.
                self.tick_load.fill(0.)
                self.tick_moment.fill(0.)
                forces(self.model, d, self.groups, self.tick_load, self.tick_moment, net=True)
                replace = abs(self.tick_load) > self.load_n
                self.load_n[replace] = abs(self.tick_load[replace])
                moment = self.tick_moment[replace]
                self.actual[replace] = moment[:, :3] / np.maximum(moment[:, 3:], 1e-6)
        if not self.peak_support:
            self.actual /= np.maximum(self.load_n[:,None], 1e-9)
            self.load_n /= DECIMATION
        self.f += 1
        return True

    def compare(self):
        if self.free:
            return np.zeros((9, 3)), np.zeros(9, bool), self.load_n > 1., np.zeros(9)
        target = self.labels.xyz[self.f].numpy()
        active = self.labels.active[self.f].numpy()
        real = self.load_n > 1.
        error = np.linalg.norm(self.actual-target, axis=-1)
        return target, active, real, error


def marker(scene, pos, color, radius, end=None):
    g = scene.geoms[scene.ngeom]
    scene.ngeom += 1
    mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_SPHERE, np.full(3,radius), pos.astype(float),
                    np.eye(3).ravel(), np.array(color, np.float32))
    if end is not None:
        mj.mjv_connector(g, mj.mjtGeom.mjGEOM_CAPSULE, radius, pos.astype(float), end.astype(float))
    g.emission = .6


def screen_marks(scene, rect, points):
    """Make points under the soles/palms readable through the robot and box."""
    width, height = rect.width, rect.height
    cam = mj.mjv_averageCamera(*scene.camera)
    right = np.cross(cam.forward, cam.up)
    focal = height * cam.frustum_near / (cam.frustum_top - cam.frustum_bottom)
    for point, color in points:
        v = point - cam.pos
        depth = v @ cam.forward
        if depth < cam.frustum_near:
            continue
        x = round(width*.5 + focal * (v @ right) / depth)
        y = round(height*.5 + focal * (v @ cam.up) / depth)
        if not (0 <= x < width and 0 <= y < height):
            continue
        size = 12 if color == REF else 8
        if color == REAL:
            lines = [(-size, 0, size*2, 0), (0, -size, 0, size*2)]
        else:
            lines = [(-size, edge, size*2, 0) for edge in (-size, size)]
            lines += [(edge, -size, 0, size*2) for edge in (-size, size)]
        for pad, rgba in ((2, (.05,.07,.11,1.)), (1, (*color[:3], 1.))):
            for u, v, dx, dy in lines:
                mark = mj.MjrRect(rect.left+x+u-pad, rect.bottom+y+v-pad, dx+pad*2+1, dy+pad*2+1)
                mj.mjr_rectangle(mark, *rgba)


def goal_indicator(scene, rect, point):
    """Keep the target visible through the robot, or point to it at the viewport edge."""
    w, h = rect.width, rect.height
    if min(w, h) < 90:
        return
    cam = mj.mjv_averageCamera(*scene.camera)
    delta = point - cam.pos
    depth = delta @ cam.forward
    uv = np.array([delta @ np.cross(cam.forward, cam.up), delta @ cam.up])
    uv *= h * cam.frustum_near / ((cam.frustum_top - cam.frustum_bottom) * max(depth, cam.frustum_near))
    half = np.array([w, h])*.5
    scale = max(1., np.max(np.abs(uv)/(half-32)))
    center = np.array([rect.left, rect.bottom]) + half + uv/scale
    if scale > 1:
        direction = uv / np.linalg.norm(uv)
        side = np.array([-direction[1], direction[0]])
        offsets = [direction*(10-t) + sign*side*t*.68 for sign in (-1, 1) for t in range(19)]
    else:
        offsets = [(i*s, (12-i)*t) for i in range(13) for s in (-1, 1) for t in (-1, 1)]
    for size, color in ((5, (.03, .12, .04, 1.)), (3, (.35, 1., .25, 1.))):
        for offset in offsets:
            x, y = np.rint(center+offset).astype(int)
            mj.mjr_rectangle(mj.MjrRect(x-size//2, y-size//2, size, size), *color)


def pick_goal(display, panel):
    win = display.window
    x, y = gl.get_cursor_pos(win)
    ww, wh = gl.get_window_size(win)
    fw, fh = gl.get_framebuffer_size(win)
    w = fw - panel.width
    if min(ww, wh, w, fh) <= 0:
        return None
    u, v = (x*fw/ww - panel.width)/w, 1-y/wh
    if not (0 <= u <= 1 and 0 <= v <= 1):
        return None
    point = np.zeros(3)
    geom, flex, skin = (np.zeros(1, dtype=np.int32) for _ in range(3))
    body = mj.mjv_select(display.model, display.data, display.opt, w/fh, u, v, display.scene,
                         point, geom, flex, skin)
    if body >= 0 and geom[0] >= 0 and (body == 0 or display.model.geom_type[geom[0]] == mj.mjtGeom.mjGEOM_PLANE
                                       or geom[0] == display.model.geom("support_box").id):
        return point[:2]
    return None


def draw_scan(scene, player):
    """Recompute the policy scan at the displayed pose, including while paused."""
    from partymimic.acp.planner import scan
    state = player.state()
    grid = player.actor.grid
    if getattr(player.actor, "context_grid", None) is not None:
        grid = player.actor.context_grid
    if player.planner is None:
        grid = grid[4:13, 2:9]
    heights = scan(state, player.scene_box, grid)
    local = torch.cat((grid.reshape(-1, 2), heights.T), dim=1)
    points = state[0] + local @ yaw_mat(state[1])[0].T
    inner = (local[:, 0].abs() <= .401) & (local[:, 1].abs() <= .301)
    for xyz, tracker in zip(points.detach().numpy(), inner.tolist()):
        color = (.35, 1., .52, 1.) if tracker else (.36, .60, 1., 1.)
        marker(scene, xyz, color, .013)


def draw_ghost(display, player, pose, color):
    """Append a display-only forward-kinematic pose, excluding the terrain."""
    d = display
    d.ghost.qpos[:] = pose
    d.ghost.mocap_pos[:] = player.data.mocap_pos
    d.ghost.mocap_quat[:] = player.data.mocap_quat
    mj.mj_forward(d.model, d.ghost)
    count = d.scene.ngeom
    mj.mjv_addGeoms(d.model, d.ghost, d.opt, mj.MjvPerturb(), mj.mjtCatBit.mjCAT_DYNAMIC, d.scene)
    box = d.model.geom("support_box").id
    for i in range(count, d.scene.ngeom):
        g = d.scene.geoms[i]
        if g.objid == box:
            g.rgba[3] = 0.
        else:
            g.matid = -1
            g.rgba[:] = color


def draw(display, player, flags, paused, slow, panel):
    d, p = display, player
    d.data.mocap_pos[:] = p.data.mocap_pos
    d.data.mocap_quat[:] = p.data.mocap_quat
    d.update(p.data.qpos)
    scene = d.scene
    mj.mjv_updateScene(d.model, d.data, d.opt, None, d.camera, mj.mjtCatBit.mjCAT_ALL, scene)
    if p.xy_goal:
        recorded = p.goal_mode == "recorded" or not p.accepts_goal
        world = p.motion.goal_xy_w[p.f].numpy() if recorded else p.goal_world
        xy = torch.as_tensor(world, dtype=torch.float32)
        z = top(p.scene_box.reshape(-1, 7), xy[:1], xy[1:]).item()
        point = np.r_[world, z+.07]
        marker(scene, point, (.35, 1., .25, 1.), .067)
        marker(scene, point, (.35, 1., .25, .7), .009, point + [0., 0., .43])
    if flags["ghost"] and not p.free:
        draw_ghost(d, p, p.pose[p.f], (1., .58, .12, .24))
    predictions = p.forecast()
    for i, pose, _ in predictions:
        draw_ghost(d, p, pose, FORECAST_COLORS[i])
    target, active, real, error = p.compare()
    marks = []
    if flags["next"] and p.planner is not None:
        marks.extend((x, NEXT) for x in p.predicted)
    elif flags["next"]:
        xyz, valid = p.labels.targets([p.f])
        _, plan, _ = p.actor.inputs(p.state(), p.scene_box, xyz, valid, None)
        for x in xyz[0][plan[0].any(-1)].numpy():
            marks.append((x, NEXT))
    lines = ["Site        Load" if p.free else "Site        Ref    Load       Gap"]
    for i, name in enumerate(NAMES):
        if active[i] and flags["ref"]:
            marks.append((target[i], REF))
        if real[i] and flags["real"]:
            marks.append((p.actual[i], REAL))
            if active[i] and flags["ref"] and error[i] > .001:
                marker(scene, p.actual[i], (1., .92, .4, 1.), .005, target[i])
        gap = f"{error[i]*100:.1f} cm" if active[i] and real[i] else ("miss" if active[i] else "extra" if real[i] else "-")
        lines.append(f"{name:<10} {p.load_n[i]:4.0f} N" if p.free else f"{name:<10} {'yes' if active[i] else ' - ':>3}   {p.load_n[i]:4.0f} N   {gap}")
    w, h = gl.get_framebuffer_size(d.window)
    if w < 3 or not h:
        return
    if flags.get("scan"):
        draw_scan(scene, p)
    panel.draw(w, h, p, flags, paused, slow, d.context)
    rect = mj.MjrRect(panel.width, 0, w-panel.width, h)
    mj.mjr_render(rect, scene, d.context)
    screen_marks(scene, rect, marks)
    if p.xy_goal:
        goal_indicator(scene, rect, point)
    panel.capture(p, rect, d.context)
    def overlay(where, rows):
        mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, where, rect, "\n".join(rows), None, d.context)
    # Long recorded stair IDs must leave room for the contact table. Retain the
    # suffix that distinguishes clips with identical source names.
    max_name = max(20, rect.width // 12 - 47)
    name = p.name if len(p.name) <= max_name else p.name[:max_name-11] + "..." + p.name[-8:]
    heading = [
        f"ACP   Stage {p.stage}{p.variant_label}   /   {p.iteration:,}   /   {'PAUSE' if paused else '0.25x' if slow else '1x'}",
        (("box58 + " if p.combined else "") + f"{name}    {p.f / 50:.1f} s") if p.free
        else f"{name}    {p.f}/{len(p.pose)-1}",
        ("Reference motion  /  no command input" if p.v5 and p.encoder == "reference" else
         ("Goal  " + p.goal_mode) if p.xy_goal else
         ("Manual" if flags["manual"] else "Cruise" if p.free else "Recorded") + "   vx %.2f   vy %.2f   yaw %.2f" % tuple(p.command)),
    ]
    if p.xy_goal:
        distance = np.linalg.norm(world-p.data.qpos[:2])
        source = p.terrain_goal if recorded and p.box else "flat label" if recorded else p.goal_mode
        heading.append(f"Goal XY  ({world[0]:.2f}, {world[1]:.2f}) m     Distance  {distance:.2f} m     {source}")
    if p.dagger:
        heading.append("Reference teacher" if p.encoder == "reference" else "Contact student")
    mode = "Fixed" if d.lock_center else "Follow" if d.follow else "World"
    heading.append(f"Camera  {mode}    Right drag / Arrows  Orbit    F  Follow    L  Lock center")
    for i, _, velocity in predictions:
        speed = np.linalg.norm(velocity[:3])
        joint_rate = np.sqrt(np.mean(np.square(velocity[6:])))
        heading.append(f"{('Blue', 'Pink')[i]}  +{100*(i+1)} ms    Root {speed:.2f} m/s    Joint RMS {joint_rate:.2f} rad/s")
    overlay(mj.mjtGridPos.mjGRID_TOPLEFT, heading)
    overlay(mj.mjtGridPos.mjGRID_TOPRIGHT, lines)
    overlay(mj.mjtGridPos.mjGRID_BOTTOMLEFT, [
        "Space  Pause      .  Step      /  Slow      R  Reset      B  Terrain" if p.free else
        "Space  Pause      .  Step      /  Slow      R  Reset      C  First support      Home  Start",
        "M  Goal input    Stick / WASD or left click    T  Here    Esc  Quit" if p.xy_goal else
        "M  Manual pad or WASD + QE      Esc  Quit"])
    gl.swap_buffers(d.window)


CAMERA_KEYS = {gl.KEY_LEFT, gl.KEY_RIGHT, gl.KEY_UP, gl.KEY_DOWN}


def orbit_camera(display, keys, dt):
    horizontal = (gl.KEY_RIGHT in keys) - (gl.KEY_LEFT in keys)
    vertical = (gl.KEY_UP in keys) - (gl.KEY_DOWN in keys)
    if horizontal or vertical:
        display.follow = False
        camera = display.camera
        camera.azimuth += horizontal * 90 * dt
        camera.elevation = np.clip(camera.elevation - vertical * 60 * dt, -85., 5.)


def run(args, Display, controls, gamepad):
    torch.set_num_threads(1)
    p = Player(args)
    if args.headless_steps is not None:
        for _ in range(args.headless_steps):
            if not p.step():
                break
        print(p.iteration, p.encoder, p.name, p.f, "load N", p.load_n.round(1), "base", p.data.qpos[:3])
        for i, pose, velocity in p.forecast():
            print(f"Forecast +{100*(i+1)} ms", "base", pose[:3], "velocity", velocity[:3])
        return
    if not gl.init():
        raise RuntimeError("GLFW requires a desktop")
    display = panel = None
    try:
        title = f"T3   |   ACP Stage {p.stage}{p.variant_label}   |   {p.iteration:,}"
        window = gl.create_window(1460, 820, title, None, None)
        if not window:
            raise RuntimeError("Cannot create ACP window")
        gl.make_context_current(window)
        gl.swap_interval(1)
        display = Display(window, p.model, args.ckpt, True)
        panel = TerrainPanel(stairs=bool(p.clips[2]), sit=bool(p.clips[3]), mixed=p.free,
                             split_stairs=bool(p.down_start) and not p.free, recording=(p.log_dir, p.iteration),
                             prediction=p.future_motion is not None if p.future_trained else None)
        display.ghost = mj.MjData(p.model)
        display.follow_angle = 85.
        display.orbit_button = gl.MOUSE_BUTTON_RIGHT
        display.follow = False
        display.camera.azimuth = display.follow_angle
        display.camera.lookat[:] = p.data.qpos[:3]
        flags = dict(scan=getattr(args, "show_elevation", False), ref=not p.free, real=True, next=True, ghost=p.stage == 1,
                     manual=getattr(args, "acp_manual", False))
        keys = set()
        camera_keys = set()
        paused = slow = single = False

        def click(win, button, action, mods):
            if button == gl.MOUSE_BUTTON_RIGHT:
                display.drag = None
                display.panel_drag = action == gl.PRESS and panel.hit(win) is not None
                if action == gl.PRESS and not display.panel_drag:
                    display.drag = gl.get_cursor_pos(win)
                return
            if button != gl.MOUSE_BUTTON_LEFT or gl.get_mouse_button(win, gl.MOUSE_BUTTON_RIGHT):
                return
            target = panel.hit(win) if action == gl.PRESS else None
            display.panel_drag = target is not None
            display.drag = None
            if target in (2, 5) and panel.split_stairs:
                if p.box != 2:
                    p.bookmarks[p.box] = (p.index, p.start)
                p.box = 2
                p.index = p.down_start if target == 5 else 0
                p.load(0)
            elif target in (0, 1, 2, 3, 4):
                p.select_terrain(target)
            elif isinstance(target, tuple) and target[0] == "stair" and p.box == 2:
                p.index = target[1]
                p.load(0)
            elif target == "scan":
                flags["scan"] = not flags["scan"]
            elif isinstance(target, tuple) and target[0] == "prediction":
                p.toggle_prediction(target[1])
            elif target == "goal":
                p.cycle_goal()
            elif target == "policy":
                p.select_encoder("reference" if p.encoder == "contact" else "contact")
            elif (action == gl.PRESS and target is None and p.goal_mode == "mouse"
                  and p.accepts_goal and display.model is p.model):
                display.panel_drag = True
                xy = pick_goal(display, panel)
                if xy is not None:
                    p.goal_world[:] = xy
            elif target == "record":
                panel.toggle_recording(p)

        gl.set_mouse_button_callback(window, click)

        def key(win, k, scancode, action, mods):
            nonlocal paused, slow, single
            if action == gl.RELEASE:
                keys.discard(k)
                camera_keys.discard(k)
            if action != gl.PRESS:
                return
            if k in CAMERA_KEYS:
                camera_keys.add(k)
                return
            if k == gl.KEY_F:
                display.lock_center = False
                display.follow = not display.follow
                return
            if k == gl.KEY_L:
                display.follow = False
                display.lock_center = not display.lock_center
                return
            keys.add(k)
            if k in (gl.KEY_P, gl.KEY_4, gl.KEY_5) and p.future_trained:
                p.toggle_prediction({gl.KEY_P: 3, gl.KEY_4: 1, gl.KEY_5: 2}[k])
                return
            toggles = {gl.KEY_H:"scan",gl.KEY_1:"ref",gl.KEY_2:"real",gl.KEY_3:"next",gl.KEY_G:"ghost",gl.KEY_M:"manual"}
            if p.xy_goal and k == gl.KEY_M:
                if p.accepts_goal:
                    p.cycle_goal()
            elif p.xy_goal and k == gl.KEY_T and p.goal_mode != "recorded":
                p.goal_world[:] = p.data.qpos[:2]
            elif k in toggles:
                flags[toggles[k]] = not flags[toggles[k]]
            elif k == gl.KEY_F9:
                panel.toggle_recording(p)
            elif k == gl.KEY_TAB and p.reference_frames:
                p.select_encoder("reference" if p.encoder == "contact" else "contact")
            elif k == gl.KEY_ESCAPE:
                gl.set_window_should_close(win, True)
            elif k == gl.KEY_SPACE:
                paused = not paused
            elif k == gl.KEY_PERIOD:
                paused = single = True
            elif k == gl.KEY_SLASH:
                slow = not slow
            elif k in (gl.KEY_R, gl.KEY_C, gl.KEY_HOME):
                p.reset({gl.KEY_R:p.start, gl.KEY_C:p.first, gl.KEY_HOME:0}[k])
            elif k == gl.KEY_B:
                p.cycle_terrain()
            elif k in (gl.KEY_LEFT_BRACKET, gl.KEY_RIGHT_BRACKET):
                p.index += 1 if k == gl.KEY_RIGHT_BRACKET else -1
                p.load(0 if p.box == 3 else p.default_start)
        gl.set_key_callback(window, key)
        due = last_camera = time.monotonic()
        while not gl.window_should_close(window):
            gl.poll_events()
            if display.model is not p.model:
                # Rebind all model-specific MuJoCo buffers outside the GLFW callbacks.
                # Keep the window, camera, active encoder and panel controls intact.
                display.context.free()
                display.model = p.model
                display.data = mj.MjData(p.model)
                display.ghost = mj.MjData(p.model)
                display.scene = mj.MjvScene(p.model, maxgeom=1536)
                display.context = mj.MjrContext(p.model, mj.mjtFontScale.mjFONTSCALE_150)
                due = time.monotonic()
            now = time.monotonic()
            if camera_keys:
                orbit_camera(display, camera_keys, min(now - last_camera, .05))
            last_camera = now
            panel.capture_pending = False
            if single or (not paused and now >= due):
                if p.xy_goal:
                    if p.goal_mode == "pad" and p.accepts_goal:
                        p.move_goal(controls(keys, gamepad(args.gamepad)))
                    command = None if p.goal_mode == "recorded" else p.goal_world
                else:
                    command = pad_command(controls(keys, gamepad(args.gamepad))) if flags["manual"] else None
                if p.step(command):
                    panel.capture_pending = panel.recorder.active
                else:
                    p.reset(p.start)
                due = (now if single or now-due > .1 else due) + (.08 if slow else .02)
                single = False
            draw(display, p, flags, paused, slow, panel)
    finally:
        if panel is not None:
            panel.recorder.stop()
        if display:
            display.context.free()
        gl.terminate()
