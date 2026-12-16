"""Interactive T3 kinematic play using WBC mm_core, GLFW and MuJoCo."""
import argparse
from contextlib import contextmanager, ExitStack
import json
import math
from pathlib import Path
import platform
import secrets
import struct
import subprocess
import tempfile
import time

import glfw as gl
import mujoco as mj
import numpy as np

if __package__:
    from . import random_pad
    from .play_world import PRESETS, World
    from .play_panel import Panel
    from .play_video import Recorder
else:
    import random_pad
    from play_world import PRESETS, World
    from play_panel import Panel
    from play_video import Recorder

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
    def __init__(self, config, enabled=False, fast_reverse=False):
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
        if stopped or any(manual[:4]) or manual[4] > .15 or manual[6]:
            if self.enabled:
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
    def __init__(self, window, model, checkpoint=None):
        self.window = window
        self.panel_drag = False
        self.title = f"T3  /  {checkpoint.stem}  /  MuJoCo" if checkpoint else "T3  /  Motion Matching"
        self.model = model
        self.data = mj.MjData(model)
        self.ghost = mj.MjData(model) if checkpoint else None
        self.xy = None
        if checkpoint:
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
        self.camera.azimuth = 0
        self.follow = True
        self.context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150)
        self.drag = None
        gl.set_scroll_callback(window, self.zoom)
        gl.set_cursor_pos_callback(window, self.orbit)

    def zoom(self, window, dx, dy):
        self.camera.distance = np.clip(self.camera.distance * .9**dy, .7, 12.)

    def orbit(self, window, x, y):
        if self.panel_drag:
            return
        if gl.get_mouse_button(window, gl.MOUSE_BUTTON_LEFT):
            if self.drag:
                self.follow = False
                self.camera.azimuth -= (x-self.drag[0])*.3
                self.camera.elevation = np.clip(self.camera.elevation-(y-self.drag[1])*.3, -85., 5.)
            self.drag = x, y
        else:
            self.drag = None

    def update(self, pose):
        self.data.qpos[:] = pose
        mj.mj_forward(self.model, self.data)
        self.camera.lookat[:] = pose[:3]
        if self.follow:
            w, x, y, z = pose[3:7]
            yaw = math.degrees(math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
            self.camera.azimuth += .16*math.remainder(yaw-self.camera.azimuth, 360.)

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
        panel.draw(width, height, paused, self.follow, self.context)
        viewport = mj.MjrRect(panel.width, 0, width-panel.width, height)
        mj.mjv_updateScene(self.model, self.data, self.opt, None, self.camera, mj.mjtCatBit.mjCAT_ALL, self.scene)
        world.draw(self.scene)
        if panel.reference and world.policy:
            self.draw_reference(world.policy)
        self.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        if self.xy:
            self.xy.draw_scene(self.scene)
        mj.mjr_render(viewport, self.scene, self.context)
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
        for corner, text in ((mj.mjtGridPos.mjGRID_TOPLEFT, hud), (mj.mjtGridPos.mjGRID_BOTTOMLEFT, help_text)):
            mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, corner, viewport, text, "", self.context)
        if self.xy:
            self.xy.draw_panel(viewport, self.context)
        if capture:
            panel.recorder.capture(viewport, self.context)
        gl.swap_buffers(self.window)


def play(window, display, policy, slot, panel, world, runtimes):
    auto = panel.auto
    step = policy or world.step
    preview = policy and policy.use_preview

    def configure():
        world.configure(panel.terrain, panel.spawn)
        world.closed_loop = panel.closed_loop
        world.native = runtimes[panel.mode]
        if policy:
            policy.mm_step = world.step
            policy.use_preview = preview or panel.mode == "perceptive"
        display.camera.azimuth = panel.spawn[2]
        print(f"Play: {panel.mode} / {panel.terrain} / spawn={panel.spawn} / z={world.z:.2f}", flush=True)

    configure()
    keys = set()
    taps = set()
    paused = False
    reset = False
    resume_ticks = 0
    b_held = False

    def click(win, button, action, mods):
        nonlocal reset, paused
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
        elif item == "reference" and policy:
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
        elif key == gl.KEY_V and display.xy:
            display.xy.markers = not display.xy.markers
        elif key == gl.KEY_F:
            auto.toggle()
        elif key == gl.KEY_R:
            reset = True
        elif key == gl.KEY_P:
            paused = not paused

    def advance(sample, reset=False):
        pose, control = step(sample, reset=reset)
        display.update(pose)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show-reference", action="store_true")
    parser.add_argument("--show-elevation", action="store_true")
    parser.add_argument("--mm-mode", choices=("ordinary", "perceptive"), default="ordinary")
    parser.add_argument("--terrain", choices=PRESETS, default="flat")
    parser.add_argument("--spawn", type=float, nargs=3, metavar=("X", "Y", "YAW_DEG"), default=(0., 0., 0.))
    parser.add_argument("--motion-format", choices=("ordinary", "motion_matching"),
                        help="Reference for policy play (default: checkpoint setting)")
    parser.add_argument("--ckpt", type=Path, help="Track MM with a trusted T3 joint policy in MuJoCo")
    parser.add_argument("--package", choices=sorted(p.name for p in PACKAGES.glob("mmrp-*")))
    parser.add_argument("--auto", action="store_true", help="Start with random pad control (F or gamepad B)")
    parser.add_argument("--fast-reverse", action="store_true", help="Auto-hold Shift+S instead of random inputs")
    parser.add_argument("--config", type=Path, default=HERE/"flat.json", help="Joystick sampling configuration")
    parser.add_argument("--seed", type=int, help="Repeat the same random inputs (default: new seed each run)")
    parser.add_argument("--gamepad", type=int, choices=range(16), help="GLFW slot (auto-select by default)")
    args = parser.parse_args()
    if not np.isfinite(args.spawn).all():
        parser.error("--spawn needs finite coordinates")
    cfg = json.loads(args.config.read_text())
    cfg["seed"] = secrets.randbits(32) if args.seed is None else args.seed
    if args.package:
        cfg["package"] = args.package
    random_pad.validate(cfg)
    auto = AutoPad(cfg, args.auto, args.fast_reverse)
    print(f"Random pad seed: {cfg['seed']}   |   F / gamepad B toggles AUTO", flush=True)
    model = mj.MjModel.from_xml_path(str(MJCF))
    policy = None
    if args.ckpt:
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
    panel.reference = args.show_reference and policy is not None
    panel.elevation = args.show_elevation
    with ExitStack() as stack:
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
            if args.ckpt and policy.obs_err == "xy":
                title += " | XY"
            if policy is not None and policy.use_preview:
                title += " | MM preview"
            if args.fast_reverse:
                title += " | Fast reverse"
            window = gl.create_window(1480, 800, title, None, None)
            if not window:
                raise RuntimeError("Cannot open GLFW window")
            gl.make_context_current(window)
            gl.swap_interval(1)
            display = Display(window, model, args.ckpt)
            if args.ckpt and policy.obs_err == "xy":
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
