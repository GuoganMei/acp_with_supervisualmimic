"""Interactive T3 play with MM or direct velocity control, GLFW and MuJoCo."""
import argparse
import json
import math
import platform
import secrets
import struct
import subprocess
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import glfw as gl
import mujoco as mj
import numpy as np

if __package__:
    from . import random_pad
    from .play_panel import Panel
    from .play_video import Recorder
    from .play_world import PRESETS, World
else:
    import random_pad
    from play_panel import Panel
    from play_video import Recorder
    from play_world import PRESETS, World

HERE = Path(__file__).resolve().parent
SDK = HERE / "lib/mm_core"
PACKAGES = SDK / "runtime_packages"
PERCEPTIVE = HERE/"lib/mm_perception/runtime_packages/mmrs-f6c989aec05aa1f7"
DEFAULT = "mmrp-647c298a051715df"
MJCF = HERE.parent / "assets/t3_27dof/t3_27.xml"
DT = 1 / random_pad.FPS
NEUTRAL = (0., 0., 0., 0., 0., 0., 0)
# mmr_pad_state bits. GLFW and the SDK agree on the buttons used below.
STOP, IDLE, MODE, RESUME, TARGET = 1, 4, 8, 128, 1024
MODES = ("Yaw rate", "Target turn", "Face & Go")
VELOCITY_DEMO = (
    (1, "stand", ()), (3, "forward", (gl.KEY_W,)), (3, "left arc", (gl.KEY_W, gl.KEY_Q)),
    (2, "stop", ()), (2, "left", (gl.KEY_A,)), (2, "right", (gl.KEY_D,)),
    (2, "reverse", (gl.KEY_S,)), (2, "turn right", (gl.KEY_E,)), (2, "stop", ()),
)


@contextmanager
def runtime(model, package, windows=False, sensor=None):
    """Keep the native runtime alive between samples; match the MJCF joint order by name."""
    sdk = HERE/"lib/mm_perception" if sensor else SDK
    flags = ["-DMM_PERCEPTION"] if sensor else []
    lib = sdk/"lib"/f"{platform.machine()}-linux-gnu"/"libmmr_core.a"
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp)/"rollout"
        subprocess.run(["g++", "-std=c++17", "-O2", *flags, "-I", sdk/"include", HERE/"rollout.cpp",
                        lib, "-pthread", "-o", binary], check=True)
        command = [binary, package, "--live"] + (["--windows"] if windows else [])
        width = (12 if windows else 1) * 34 + 8 + (4 if sensor else 0)
        with subprocess.Popen(command, stdin=-1, stdout=-1) as proc:
            names = proc.stdout.readline().decode().split()
            expected = [model.joint(i).name for i in range(1, model.njnt)]
            if len(names) != 27 or set(names) != set(expected):
                raise RuntimeError("MM package failed to load or its joints do not match T3")
            order = list(range(7)) + [7 + names.index(name) for name in expected]

            def step(pad, reset=False):
                frame = sensor.frame(reset) if sensor else b""
                feedback = sensor.feedback(reset) if sensor else b""
                proc.stdin.write((b"0\n" if reset else b"") + frame + b"-1\n" + struct.pack("=7d", *pad) + feedback)
                proc.stdin.flush()
                raw = proc.stdout.read(width*8)
                if len(raw) != width*8:
                    raise RuntimeError("mm_core stopped before returning a full pose")
                row = np.frombuffer(raw, dtype=np.float64)
                if sensor:
                    sensor.observe(row[-4:])
                    row = row[:-4]
                poses = row[:-8].reshape(-1, 34)[:, order]
                return (poses if windows else poses[0]), row[-8:]

            yield step


def stick(x, y):
    length = math.hypot(x, y)
    if length < .12:
        return 0., 0.
    return x/max(1., length), y/max(1., length)


def controls(keys, gamepad=None):
    """GLFW axes are down-positive; mm-input expects up-positive and triggers in [0,1]."""
    lx, ly, rx, ry, lt, rt, buttons = NEUTRAL
    if gamepad is not None:
        x, y, u, v, left, right = gamepad.axes
        lx, ly = stick(x, -y)
        rx, ry = stick(u, -v)
        lt, rt = (left+1)/2, (right+1)/2
        buttons = sum(1 << i for i, value in enumerate(gamepad.buttons) if value)
        buttons &= STOP | IDLE | MODE | RESUME | TARGET
    x = (gl.KEY_D in keys) - (gl.KEY_A in keys)
    y = (gl.KEY_W in keys) - (gl.KEY_S in keys)
    if x or y:
        lx, ly = stick(x, y)
        if gl.KEY_LEFT_CONTROL in keys or gl.KEY_RIGHT_CONTROL in keys:
            lx, ly, lt = lx*.45, ly*.45, 0.
        elif gl.KEY_LEFT_SHIFT in keys or gl.KEY_RIGHT_SHIFT in keys:
            lt = 1.
    turn = (gl.KEY_E in keys) - (gl.KEY_Q in keys)
    if turn:
        rx, ry = turn, 0.
    x = (gl.KEY_RIGHT in keys) - (gl.KEY_LEFT in keys)
    y = (gl.KEY_UP in keys) - (gl.KEY_DOWN in keys)
    if x or y:
        rx, ry = stick(x, y)
        buttons |= TARGET
    for key, bit in ((gl.KEY_SPACE, STOP), (gl.KEY_ENTER, RESUME), (gl.KEY_Y, MODE), (gl.KEY_X, IDLE)):
        if key in keys:
            buttons |= bit
    return lx, ly, rx, ry, lt, rt, buttons


def gamepad_state(selected):
    slots = range(gl.JOYSTICK_1, gl.JOYSTICK_LAST+1) if selected is None else [selected]
    for slot in slots:
        if gl.joystick_present(slot) and gl.joystick_is_gamepad(slot):
            state = gl.get_gamepad_state(slot)
            if state is not None:
                return state
    return None


class AutoPad:
    """Send a continuous sequence of independently sampled plans to the live runtime."""
    def __init__(self, config, enabled=False, fast_reverse=False, velocity=False,
                 depth_pad=None, speed=.8, drive_seconds=None):
        self.depth_pad = depth_pad
        self.speed = speed
        self.drive_seconds = drive_seconds
        self.velocity = velocity
        self.config = config
        self.enabled = enabled or fast_reverse
        self.fast_reverse = fast_reverse
        self.index = -1
        self.frame = 0
        self.plan = ()
        self.status = ""

    def toggle(self):
        self.enabled = not self.enabled
        self.frame = 0
        self.plan = ()
        self.status = ""

    def reset(self):
        self.index = -1
        self.frame = 0
        self.plan = ()
        self.status = ""

    def sample(self, manual, mode, stopped):
        # Ignore tiny trigger drift. Motion axes already passed through stick().
        if self.enabled and (stopped or any(manual[:4]) or manual[4] > .15 or manual[6]):
            self.toggle()
        if not self.enabled:
            return manual
        if self.fast_reverse:
            self.frame += 1
            self.status = f"AUTO   Fast reverse   {self.frame*DT:.1f}s"
            # Arm buttons at neutral. Exit Face & Go before moving backward.
            if self.frame <= 6:
                if self.frame == 2 and mode == 2:
                    return (*NEUTRAL[:6], MODE)
                return NEUTRAL
            return controls({gl.KEY_S, gl.KEY_LEFT_SHIFT})
        if self.depth_pad:
            pad = self.depth_pad(self.frame, self.speed, self.drive_seconds)
            self.status = f"AUTO   {'Forward' if pad[1] else 'Hold'}    {self.frame*DT:.1f} s"
            self.frame += 1
            return pad
        if self.velocity:
            # Exercise the manual mapping without reading motion files or SDK configuration.
            t = self.frame % (sum(s for s, _, _ in VELOCITY_DEMO) * random_pad.FPS)
            self.frame += 1
            for seconds, name, keys in VELOCITY_DEMO:
                if t < seconds * random_pad.FPS:
                    self.status = f"AUTO    {name}"
                    return controls(set(keys))
                t -= seconds * random_pad.FPS
        if self.frame >= len(self.plan):
            self.index += 1
            self.plan, self.events = random_pad.session(self.config, self.index)
            self.frame = self.event = 0
            self.restore_yaw = False
        i = self.frame
        self.frame += 1
        if i >= self.events[self.event][1]:
            self.event += 1
        # Offline clips start in yaw-rate mode. Restore it during the initial neutral
        # interval if the previous plan finished in Face & Go, without resetting the pose.
        if i == 1 and mode == 2:
            self.restore_yaw = True
        if self.restore_yaw and 1 <= i < 4:
            self.plan[i, 6] = MODE
        self.status = f"AUTO  #{self.index+1}    {i*DT:.1f}s    {self.events[self.event][2]}"
        return self.plan[i]


class Display:
    def __init__(self, window, model, checkpoint=None, velocity=False):
        self.window = window
        self.panel_drag = False
        self.title = f"T3  /  {checkpoint.stem}  /  MuJoCo" if checkpoint else "T3  /  Motion Matching"
        self.model = model
        self.data = mj.MjData(model)
        self.ghost = mj.MjData(model) if checkpoint and not velocity else None
        self.xy = None
        if checkpoint and not velocity:
            if __package__:
                from .xy_overlay import XYOverlay
            else:
                from xy_overlay import XYOverlay
            self.xy = XYOverlay()
        self.scene = mj.MjvScene(model, maxgeom=1536)
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3:] = 0
        self.camera = mj.MjvCamera()
        self.camera.distance = 3.25 if checkpoint else 2.9
        self.camera.elevation = -23 if checkpoint else -17
        self.follow_angle = 0.
        self.camera.azimuth = 0
        self.follow = True
        self.lock_center = False
        self.context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150)
        self.drag = None
        gl.set_scroll_callback(window, self.zoom)
        self.orbit_button = gl.MOUSE_BUTTON_LEFT
        gl.set_cursor_pos_callback(window, self.orbit)

    def zoom(self, window, dx, dy):
        self.camera.distance = np.clip(self.camera.distance * .9**dy, .7, 12.)

    def orbit(self, window, x, y):
        if self.panel_drag:
            return
        if gl.get_mouse_button(window, self.orbit_button):
            if self.drag:
                self.follow = False
                self.camera.azimuth -= (x-self.drag[0])*.3
                self.camera.elevation = np.clip(self.camera.elevation-(y-self.drag[1])*.3, -85., 5.)
            self.drag = x, y
        else:
            self.drag = None

    def pick_ground(self, panel_width):
        """Return the world XY of a hit on the flat ground in the 3D viewport."""
        x, y = gl.get_cursor_pos(self.window)
        window_width, window_height = gl.get_window_size(self.window)
        framebuffer_width, framebuffer_height = gl.get_framebuffer_size(self.window)
        view_width = framebuffer_width - panel_width
        if min(window_width, window_height, view_width, framebuffer_height) <= 0:
            return None
        u = (x * framebuffer_width / window_width - panel_width) / view_width
        v = 1 - y / window_height
        if not (0 <= u <= 1 and 0 <= v <= 1):
            return None
        point = np.zeros(3)
        geom, flex, skin = (np.full(1, -1, dtype=np.int32) for _ in range(3))
        body = mj.mjv_select(self.model, self.data, self.opt, view_width / framebuffer_height,
                             u, v, self.scene, point, geom, flex, skin)
        if body == 0 and 0 <= geom[0] < self.model.ngeom and self.model.geom_type[geom[0]] == mj.mjtGeom.mjGEOM_PLANE:
            return point[:2]
        return None

    def update(self, pose):
        self.data.qpos[:] = pose
        mj.mj_forward(self.model, self.data)
        if not self.lock_center:
            self.camera.lookat[:] = pose[:3]
        if self.follow:
            w, x, y, z = pose[3:7]
            yaw = math.degrees(math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
            self.camera.azimuth += .16*math.remainder(yaw+self.follow_angle-self.camera.azimuth, 360.)

    def draw_reference(self, policy):
        # Use the same time index as the XY marker in both policy window formats.
        self.ghost.qpos[:] = policy.window[0 if policy.use_preview else 1]
        mj.mj_forward(self.model, self.ghost)
        start = self.scene.ngeom
        mj.mjv_addGeoms(self.model, self.ghost, self.opt, mj.MjvPerturb(),
                        mj.mjtCatBit.mjCAT_DYNAMIC, self.scene)
        for i in range(start, self.scene.ngeom):
            geom = self.scene.geoms[i]
            geom.matid = -1
            geom.rgba[:] = (1., .36, .06, .46)
            geom.emission = .45

    def draw(self, control, connected, paused, auto_status, sample, panel, world, capture=False):
        width, height = gl.get_framebuffer_size(self.window)
        if width < 3 or height < 1:
            return
        if panel.depth:
            panel.reference_active = world.policy.reference_active
        panel.draw(width, height, paused, self.follow, self.context)
        viewport = mj.MjrRect(panel.width, 0, width-panel.width, height)
        mj.mjv_updateScene(self.model, self.data, self.opt, None, self.camera, mj.mjtCatBit.mjCAT_ALL, self.scene)
        world.draw(self.scene)
        goal = getattr(world.policy, "goal_world", None)
        if goal is not None and self.scene.ngeom < self.scene.maxgeom:
            marker = self.scene.geoms[self.scene.ngeom]
            mj.mjv_initGeom(marker, mj.mjtGeom.mjGEOM_SPHERE, np.full(3, .065),
                            np.r_[goal, .075], np.eye(3).ravel(), np.array([.35, 1., .25, 1.], np.float32))
            marker.emission = .6
            self.scene.ngeom += 1
        if panel.show_points or panel.show_depth:
            if __package__:
                from . import depth_overlay
            else:
                import depth_overlay
        if panel.reference and world.policy:
            self.draw_reference(world.policy)
        self.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        if self.xy:
            self.xy.draw_scene(self.scene)
        mj.mjr_render(viewport, self.scene, self.context)
        if panel.show_points:
            depth_overlay.draw_points(world.policy)
        if panel.elevation and panel.mode == "perceptive":
            world.draw_elevation()
        vx, vy, wz, mode, _, active, remaining, stopped = control
        state = "PAUSED" if paused else "STOPPED - center sticks + Enter / Start" if stopped else MODES[int(mode)]
        devices = "Keyboard + gamepad" if connected else "Keyboard"
        hud = (f"{self.title}    {state}\n{devices}    {'Follow' if self.follow else 'Orbit'}\n"
               f"Command   {vx:+.2f}   {vy:+.2f} m/s    {wz:+.2f} rad/s")
        if active:
            hud += f"\nTurn remaining   {math.degrees(remaining):+.0f} deg"
        if auto_status:
            lx, ly, rx, ry, lt = sample[:5]
            hud += (f"\n{auto_status}\nLS {lx:+.2f} {ly:+.2f}    RS {rx:+.2f} {ry:+.2f}    LT {lt:.2f}")
        help_text = ("WASD / LS  Move     QE / RS  Turn     Shift / LT  Fast     Ctrl  Slow\n"
                     "Arrows / R3 + RS  Target turn     Y  Mode     X  Idle     Space / A  Stop     Enter / Start  Resume\n"
                     "F / B  Auto     C  Camera     Drag  Orbit     Wheel  Zoom     R  Reset     P  Pause     Esc  Exit")
        if self.xy:
            help_text += f"\nT  Trails {'ON' if self.xy.trails else 'OFF'}     V  XY vector {'ON' if self.xy.markers else 'OFF'}"
        if panel.mode in ("velocity", "depth"):
            x, y, turn = world.policy.measured
            hud += f"\nActual      {x:+.2f}   {y:+.2f} m/s    {turn:+.2f} rad/s  (0.5 s)"
            if world.policy.heading_hold:
                hud += f"\nH   Heading hold ON     Policy yaw rate {world.policy.actor_command[2]:+.2f} rad/s"
            if world.policy.fallen:
                hud += "\nFALL    Press R to reset"
            help_text = ("WASD / LS  Move     QE / RS  Turn     Shift / LT  Fast     Ctrl  Slow     H  Heading hold\n"
                         "Space / A  Stop     Enter / Start  Resume     F / B  Demo     R  Reset     Esc  Exit")
        if panel.depth:
            branch = "Reference / Perceptive MM" if world.policy.reference_active else "Depth / D435"
            hud += f"\nTab   Encoder: {branch}"
            if world.policy.reference_error:
                hud += "\n" + world.policy.reference_error
        for corner, text in ((mj.mjtGridPos.mjGRID_TOPLEFT, hud), (mj.mjtGridPos.mjGRID_BOTTOMLEFT, help_text)):
            mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, corner, viewport, text, "", self.context)
        if self.xy:
            self.xy.draw_panel(viewport, self.context)
        top = depth_overlay.draw_image(viewport, self.context, world.policy, panel.fonts[14]) if panel.show_depth else 0
        if panel.mode in ("velocity", "depth"):
            panel.draw_velocity(viewport, self.context, top)
        if capture:
            panel.recorder.capture(viewport, self.context)
        gl.swap_buffers(self.window)


def play(window, display, policy, slot, panel, world, runtimes):
    auto = panel.auto
    step = policy or world.step
    velocity = panel.mode in ("velocity", "depth")
    preview = policy and not velocity and policy.use_preview

    def configure():
        world.configure(panel.terrain, panel.spawn)
        world.closed_loop = panel.closed_loop
        if velocity:
            policy.spawn = tuple(panel.spawn)
        else:
            world.native = runtimes[panel.mode]
        if policy and not velocity:
            policy.mm_step = world.step
            policy.use_preview = preview or panel.mode == "perceptive"
        if panel.depth:
            label = f"{panel.group}  /  {panel.models[panel.group].stem}" if panel.models else panel.recorder.name
            if policy.actor.iteration:
                label = f"{panel.group or 'Custom'}  /  {policy.actor.iteration:,}"
            display.title = f"T3  /  D435  /  {label}"
            if policy.goal_world is not None:
                display.title = f"T3  /  Goal XY  /  {policy.actor.iteration:,}  /  Right-click ground"
            gl.set_window_title(window, f"PartyMimic  |  {display.title}")
            display.follow_angle = 52.
        display.camera.azimuth = panel.spawn[2] + display.follow_angle
        print(f"Play: {panel.mode} / {panel.terrain} / spawn={panel.spawn} / z={world.z:.2f}", flush=True)

    configure()
    keys = set()
    taps = set()
    paused = False
    reset = False
    resume_ticks = 0
    b_held = False

    def toggle_encoder():
        try:
            policy.toggle_encoder(policy.connect_perceptive)
        except (OSError, RuntimeError, ValueError, KeyError, ImportError, subprocess.SubprocessError) as exc:
            policy.reference_error = "Reference unavailable: check full checkpoint and MM SDK"
            print(policy.reference_error, exc, flush=True)

    def click(win, button, action, mods):
        nonlocal reset, paused
        if button == gl.MOUSE_BUTTON_RIGHT and action == gl.PRESS and panel.depth and policy.goal_world is not None:
            target = display.pick_ground(panel.width)
            if target is not None:
                policy.goal_world[:] = target
                policy.command.fill(0)
                policy.stopped = False
                print(f"Goal XY {target[0]:.2f}, {target[1]:.2f} m", flush=True)
            return
        if button != gl.MOUSE_BUTTON_LEFT:
            return
        display.drag = None
        display.panel_drag = action == gl.PRESS and panel.hit(win) is not None
        if not display.panel_drag:
            return
        item = panel.hit(win)
        if isinstance(item, tuple):
            i, sign = item
            value = panel.spawn[i] + sign*(15 if i == 2 else .1)
            panel.spawn[i] = (value+180)%360-180 if i == 2 else round(value, 2)
        elif panel.depth and item in ("encoder_depth", "encoder_ref"):
            if policy.reference_active != (item == "encoder_ref"):
                toggle_encoder()
        elif panel.depth and item in panel.models and item != panel.group:
            if panel.recorder.active:
                panel.recorder.stop()
            policy.switch(panel.models[item])
            panel.recorder.name = f"{item}_{panel.models[item].stem}"
            panel.group, reset = item, True
        elif panel.depth and item in ("faster", "slower"):
            speed = auto.speed + (.05 if item == "faster" else -.05)
            auto.speed = round(min(2., max(.2, speed)), 2)
        elif panel.depth and item == "points":
            panel.show_points = not panel.show_points
        elif panel.depth and item == "depth_image":
            panel.show_depth = not panel.show_depth
        elif panel.depth and item == "speed_plot":
            panel.show_velocity = not panel.show_velocity
        elif item in runtimes and item != panel.mode:
            panel.mode, reset = item, True
        elif item in PRESETS and item != panel.terrain:
            panel.terrain, reset = item, True
        elif item in ("manual", "random"):
            if auto.fast_reverse:
                auto.fast_reverse = False
                auto.reset()
            if auto.enabled != (item == "random"):
                auto.toggle()
        elif item == "reference" and policy and not velocity:
            panel.reference = not panel.reference
        elif item == "elevation" and panel.mode == "perceptive":
            panel.elevation = not panel.elevation
        elif item == "feedback" and policy and panel.mode == "perceptive":
            panel.closed_loop = not panel.closed_loop
            reset = True
        elif item == "record":
            panel.recorder.toggle(panel.mode, panel.terrain)
        elif item == "pause":
            paused = not paused
        elif item == "follow":
            display.follow = not display.follow
        elif item == "default":
            panel.spawn = [0., 0., 0.]
            reset = True
        elif item == "reset":
            reset = True

    gl.set_mouse_button_callback(window, click)

    def key_event(win, key, scancode, action, mods):
        nonlocal paused, reset
        if action == gl.RELEASE:
            keys.discard(key)
        if action != gl.PRESS:
            return
        keys.add(key)
        if key in (gl.KEY_SPACE, gl.KEY_ENTER, gl.KEY_Y, gl.KEY_X,
                   gl.KEY_UP, gl.KEY_DOWN, gl.KEY_LEFT, gl.KEY_RIGHT):
            taps.add(key)
        if key == gl.KEY_ESCAPE:
            gl.set_window_should_close(win, True)
        elif key == gl.KEY_F9:
            panel.recorder.toggle(panel.mode, panel.terrain)
        elif key == gl.KEY_C:
            display.follow = not display.follow
        elif key == gl.KEY_T and display.xy:
            display.xy.trails = not display.xy.trails
        elif key == gl.KEY_TAB and panel.depth:
            toggle_encoder()
        elif key == gl.KEY_G and panel.depth:
            panel.show_points = not panel.show_points
        elif key == gl.KEY_I and panel.depth:
            panel.show_depth = not panel.show_depth
        elif key == gl.KEY_V and display.xy:
            display.xy.markers = not display.xy.markers
        elif key == gl.KEY_V and velocity:
            panel.show_velocity = not panel.show_velocity
        elif key == gl.KEY_H and velocity:
            policy.toggle_heading_hold()
        elif key == gl.KEY_F:
            auto.toggle()
        elif key == gl.KEY_R:
            reset = True
        elif key == gl.KEY_P:
            paused = not paused

    def advance(sample, reset=False):
        pose, control = step(sample, reset=reset)
        display.update(pose)
        if velocity:
            if reset:
                panel.velocity_history.clear()
            panel.velocity_history.append((control[:3], policy.measured))
        if display.xy:
            display.xy.update(pose[:2], step.target_xy, reset)
        return control

    gl.set_key_callback(window, key_event)
    sample = auto.sample(NEUTRAL, 0, False)
    control = advance(sample, reset=True)
    next_tick = time.monotonic()
    while not gl.window_should_close(window):
        gl.poll_events()
        focused = gl.get_window_attrib(window, gl.FOCUSED)
        if not focused:
            keys.clear()
        if not focused or paused or reset:
            taps.clear()
            resume_ticks = 0
        pad = gamepad_state(slot)
        b_down = pad is not None and bool(pad.buttons[gl.GAMEPAD_BUTTON_B])
        if focused and b_down and not b_held:
            auto.toggle()
        b_held = b_down
        capture = False
        now = time.monotonic()
        if reset:
            auto.reset()
            sample = auto.sample(NEUTRAL, 0, False)
            configure()
            control = advance(sample, reset=True)
            now = time.monotonic()
            next_tick, reset = now + DT, False
        if paused or not focused:
            next_tick = now + DT
        else:
            # Catch up after a slow render, but never replay a long backlog after a stall.
            next_tick = max(next_tick, now - 4*DT)
            while next_tick <= now:
                sample = controls(keys | taps, pad)
                taps.clear()
                # Very short Start taps can fall between the 30 Hz core ticks.
                if sample[-1] & STOP:
                    resume_ticks = 0
                elif sample[-1] & RESUME:
                    resume_ticks = 2
                if resume_ticks:
                    sample = (*sample[:6], sample[-1] | RESUME)
                    resume_ticks -= 1
                sample = auto.sample(sample, control[3], control[7])
                control = advance(sample)
                next_tick += DT
                if panel.recorder.active:
                    # Never skip a simulated pose when rendering falls behind.
                    capture = True
                    break
        display.draw(control, pad is not None, paused or not focused, auto.status, sample, panel, world, capture)
        gl.wait_events_timeout(max(.001, min(DT, next_tick-time.monotonic())))


def latest_velocity_checkpoint(directory):
    """Select a complete, numbered snapshot. Ignore temporary transfers, the demo and other files."""
    numbered = ((int(p.stem[5:]), p) for p in directory.glob("ckpt_*.pt")
                if p.stem[5:].isdigit() and p.is_file() and p.stat().st_size)
    return max(numbered, default=(0, None))[1]


DEPTH_GROUPS = ("local", "A", "B", "C")


def depth_checkpoints(directory, latest=False):
    """Keep the local prototype separate from the three matched DLC runs."""
    models = {}
    for group in DEPTH_GROUPS:
        root = directory / group
        path = latest_velocity_checkpoint(root) if latest else root / "demo.pt"
        if path and path.is_file() and path.stat().st_size:
            models[group] = path
    return models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show-reference", action="store_true")
    parser.add_argument("--show-elevation", action="store_true")
    parser.add_argument("--mm-mode", choices=("ordinary", "perceptive"), default="ordinary")
    parser.add_argument("--terrain", choices=(*PRESETS, "stairs", "stairs_down", "course", "sit", "mixed"),
                        help="Use --acp --acp-free --terrain course for box then stairs without a reset")
    parser.add_argument("--spawn", type=float, nargs=3, metavar=("X", "Y", "YAW_DEG"), default=(0., 0., 0.))
    parser.add_argument("--motion-format", choices=("ordinary", "motion_matching"),
                        help="Reference for policy play (default: checkpoint setting)")
    parser.add_argument("--ckpt", type=Path, help="Trusted T3 PartyMimic policy checkpoint")
    direct = parser.add_mutually_exclusive_group()
    direct.add_argument("--acp", action="store_true", help="ACP contact policy and measured contacts")
    parser.add_argument("--clips", type=Path, default=HERE.parent / "tmp/acp/clips")
    parser.add_argument("--clip", help="ACP clip stem, defaults to the first box clip")
    parser.add_argument("--start-frame", type=int, help="ACP reset frame (default 2 seconds before first box support)")
    parser.add_argument("--acp-free", action="store_true", help="Procedural ACP Stage 2/3 scene without motion files")
    parser.add_argument("--acp-goal-input", choices=("pad", "mouse", "recorded"),
                        help="XY policies only. Defaults to pad in free Play or recorded goals with clips")
    parser.add_argument("--acp-manual", action="store_true", help="Start ACP free Play with gamepad or keyboard control")
    parser.add_argument("--acp-encoder", choices=("contact", "reference"), default="contact",
                        help="Initial encoder for ACP Stage 1 Play")
    parser.add_argument("--show-prediction", action="store_true",
                        help="Start with the 100/200 ms ACP motion predictions visible (P, 4, 5)")
    parser.add_argument("--headless-steps", type=int, help="Run ACP physics without a window")
    direct.add_argument("--depth", action="store_true", help="T3 D435 + commands, no MM or reference")
    parser.add_argument("--group", choices=DEPTH_GROUPS,
                        help="Local prototype or DLC models A original, B forward-only F11, C dense F11")
    parser.add_argument("--speed", type=float, help="Forward demo speed, 0.2 to 2.0 m/s")
    parser.add_argument("--drive-seconds", type=float, help="Forward demo duration after a 1 s stand")
    parser.add_argument("--preload-perceptive", action="store_true", help="Load reference encoder and perceptive MM before opening depth Play")
    parser.add_argument("--hide-points", action="store_true", help="Hide the depth cloud at startup (G)")
    parser.add_argument("--hide-depth", action="store_true", help="Hide the D435 image at startup (I)")
    direct.add_argument("--velocity", action="store_true", help="Direct velocity control, no MM runtime or motions")
    parser.add_argument("--latest", action="store_true", help="Use the newest local ckpt_*.pt for the selected mode")
    parser.add_argument("--heading-hold", action="store_true", help="Optional IMU yaw assist for direct control (H)")
    parser.add_argument("--package", help="Blind MM runtime package (mmrp-*)")
    parser.add_argument("--auto", action="store_true", help="Start with the velocity demo or random MM pad (F or B)")
    parser.add_argument("--fast-reverse", action="store_true", help="Auto-hold Shift+S instead of random inputs")
    parser.add_argument("--config", type=Path, default=HERE/"flat.json", help="Joystick sampling configuration")
    parser.add_argument("--seed", type=int, help="Repeat the same random inputs (default: new seed each run)")
    parser.add_argument("--gamepad", type=int, choices=range(16), help="GLFW slot (auto-select by default)")
    args = parser.parse_args()
    if args.acp_goal_input and not args.acp:
        parser.error("--acp-goal-input requires --acp")
    if args.show_prediction and not args.acp:
        parser.error("--show-prediction requires --acp")
    if args.acp_manual and not (args.acp and args.acp_free and args.headless_steps is None):
        parser.error("--acp-manual requires interactive --acp --acp-free Play")
    if args.acp:
        if not args.ckpt or args.terrain not in (None, "flat", "box58", "stairs", "stairs_down", "course", "sit", "mixed"):
            parser.error("ACP requires --ckpt and supports flat, box58, stairs, stairs_down, sit, mixed or course")
        if args.terrain == "stairs_down" and args.acp_free:
            parser.error("stairs_down requires a recorded descent")
        if args.terrain == "mixed" and not args.acp_free:
            parser.error("Mixed terrain requires --acp-free")
        if args.terrain == "course" and not args.acp_free:
            parser.error("The ACP course requires --acp-free")
        if args.acp_free and args.speed is not None and not .2 <= args.speed <= 2.:
            parser.error("--speed must be 0.2..2.0")
        if __package__:
            from .acp_play import run
        else:
            from acp_play import run
        return run(args, Display, controls, gamepad_state)
    if args.terrain in ("stairs", "stairs_down", "course", "sit", "mixed"):
        parser.error(f"--terrain {args.terrain} requires --acp")
    if not np.isfinite(args.spawn).all():
        parser.error("--spawn needs finite coordinates")
    direct_control = args.velocity or args.depth
    args.terrain = args.terrain or ("up15" if args.depth else "flat")
    if args.terrain == "door" and not args.depth:
        parser.error("The passive door requires --depth")
    if not args.depth and (args.group or args.speed is not None or args.drive_seconds is not None
                           or args.hide_depth or args.hide_points or args.preload_perceptive):
        parser.error("The depth group, speed, duration and visual options require --depth")
    if args.heading_hold and not direct_control:
        parser.error("--heading-hold requires --velocity or --depth")
    if args.latest and (not direct_control or args.ckpt):
        parser.error("Use --latest with --velocity or --depth and without --ckpt")
    if args.depth:
        if (args.terrain not in ("flat", "door", "box58", "up10", "up15", "up18") or args.mm_mode != "ordinary"
                or args.motion_format or args.package or args.show_elevation or args.show_reference or args.fast_reverse):
            parser.error("--depth supports flat, door, box58 and ascending flights without MM, reverse demo or references")
        args.speed = .8 if args.speed is None else args.speed
        if not .2 <= args.speed <= 2. or (args.drive_seconds is not None and
                (not np.isfinite(args.drive_seconds) or args.drive_seconds <= 0)):
            parser.error("--speed must be 0.2..2.0 and --drive-seconds must be finite and positive")
        if args.ckpt and args.group:
            parser.error("Choose a group or supply an explicit depth checkpoint")
        args.mm_mode = "depth"
        if not args.ckpt:
            args.depth_models = depth_checkpoints(HERE.parent/"logs/t3_depth", args.latest)
            args.group = args.group or next(iter(args.depth_models), None)
            args.ckpt = args.depth_models.get(args.group)
        if args.ckpt is None or not args.ckpt.is_file():
            parser.error("Missing T3 depth checkpoint. Use --ckpt PATH or select an available group.")
        if __package__:
            from .depth_policy import DepthStep, depth_pad
        else:
            from depth_policy import DepthStep, depth_pad
        auto = AutoPad(None, args.auto, depth_pad=depth_pad, speed=args.speed, drive_seconds=args.drive_seconds)
    elif args.velocity:
        if (args.terrain != "flat" or args.mm_mode != "ordinary" or args.motion_format or args.package
                or args.show_elevation or args.show_reference):
            parser.error("--velocity only supports flat ground without MM or reference overlays")
        args.mm_mode = "velocity"
        directory = HERE.parent/"logs/t3_velocity"
        if args.latest:
            args.ckpt = latest_velocity_checkpoint(directory)
            if args.ckpt is None:
                parser.error(f"No local ckpt_*.pt in {directory}. Omit --latest to use demo.pt.")
        args.ckpt = args.ckpt or directory/"demo.pt"
        if not args.ckpt.is_file():
            parser.error(f"Missing velocity checkpoint: {args.ckpt}. Supply --ckpt PATH.")
        auto = AutoPad(None, args.auto, args.fast_reverse, velocity=True)
    else:
        cfg = json.loads(args.config.read_text())
        cfg["seed"] = secrets.randbits(32) if args.seed is None else args.seed
        if args.package:
            cfg["package"] = args.package
        random_pad.validate(cfg)
        auto = AutoPad(cfg, args.auto, args.fast_reverse)
        print(f"Random pad seed: {cfg['seed']}   |   F / gamepad B toggles AUTO", flush=True)
    model = mj.MjModel.from_xml_path(str(MJCF))
    policy = None
    if args.depth:
        policy = DepthStep(args.ckpt, heading_hold=args.heading_hold)
    elif args.velocity:
        if __package__:
            from .velocity_policy import VelocityStep
        else:
            from velocity_policy import VelocityStep
        policy = VelocityStep(args.ckpt, heading_hold=args.heading_hold)
    elif args.ckpt:
        if __package__:
            from .track_policy import PolicyStep
        else:
            from track_policy import PolicyStep
        policy = PolicyStep(args.ckpt, None, model, args.motion_format)
    elif args.motion_format:
        parser.error("--motion-format controls policy goals and requires --ckpt")
    world = World(policy)
    panel = Panel(args, auto)
    panel.recorder = Recorder(args.ckpt, random_pad.FPS)
    if panel.models:
        panel.recorder.name = f"{args.group}_{args.ckpt.stem}"
    panel.reference = args.show_reference and policy is not None
    panel.elevation = args.show_elevation
    with ExitStack() as stack:
        runtimes = {}
        if args.depth:
            def connect_perceptive():
                if not PERCEPTIVE.is_dir():
                    raise FileNotFoundError("Missing perceptive MM runtime")
                if "ref_mm" not in runtimes:
                    runtimes["ref_mm"] = stack.enter_context(runtime(model, PERCEPTIVE, windows=True, sensor=world))
                world.native = runtimes["ref_mm"]
                return world
            policy.connect_perceptive = connect_perceptive
            if args.preload_perceptive:
                print("Preparing Tab switch: reference encoder + perceptive MM...", flush=True)
                policy.prepare_reference(connect_perceptive)
        if not direct_control:
            runtimes = {"ordinary": stack.enter_context(runtime(
                model, PACKAGES/cfg["package"], windows=policy is not None and policy.use_preview))}
            if PERCEPTIVE.is_dir():
                print("Loading WBC terrain package...", flush=True)
                runtimes["perceptive"] = stack.enter_context(runtime(
                    model, PERCEPTIVE, windows=policy is not None, sensor=world))
            elif args.mm_mode == "perceptive":
                parser.error("Missing WBC runtime. Run bash motion_matching/sync_perception.sh")
            else:
                print("Perceptive mode unavailable. Run bash motion_matching/sync_perception.sh")
        panel.available = "perceptive" in runtimes
        if not gl.init():
            raise RuntimeError("GLFW needs a local graphical desktop")
        try:
            title = f"T3 | PartyMimic | {args.ckpt.stem}" if args.ckpt else "T3 | Motion Matching Play"
            if args.depth:
                title += " | D435"
            elif args.velocity:
                title += " | Velocity"
            elif not args.depth and args.ckpt and policy.obs_err == "xy":
                title += " | XY"
            if not direct_control and policy is not None and policy.use_preview:
                title += " | MM preview"
            if args.fast_reverse:
                title += " | Fast reverse"
            window = gl.create_window(1480, 800, title, None, None)
            if not window:
                raise RuntimeError("Cannot open GLFW window")
            gl.make_context_current(window)
            gl.swap_interval(1)
            display = Display(window, model, args.ckpt, direct_control)
            if args.velocity:
                display.title += "  /  Velocity"
            elif not args.depth and args.ckpt and policy.obs_err == "xy":
                display.title += "  /  XY"
            try:
                play(window, display, policy, args.gamepad, panel, world, runtimes)
            finally:
                panel.recorder.stop()
                display.context.free()
        finally:
            gl.terminate()


if __name__ == "__main__":
    main()
