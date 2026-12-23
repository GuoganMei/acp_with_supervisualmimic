"""Preview the approved T3_27 quick turn and sit. Only reference poses are rendered.

PYTHONPATH=src:motion_matching:. .venv/bin/python scripts/preview_acp_chair.py
"""

import argparse
import json
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from acp_chair import TURN, WALK, yaw
from play_physics import build_model

from partymimic.acp import chair
from partymimic.robot import get_robot

FIRST, LAST = 349, 783  # inclusive, original MM walk and turn
HOLD, SETTLE = 45, 100
JOIN = LAST - FIRST + HOLD
FPS = 50


def yaw_rotate(q, a):
    w, x, y, z = q.T
    c, t = np.cos(a * 0.5), np.sin(a * 0.5)
    return np.stack([w * c - z * t, x * c - y * t, y * c + x * t, z * c + w * t], -1)


def smooth(t):
    return t**3 * (10.0 - 15 * t + 6 * t**2)


def face_center(p, q, center):
    """Aim at the seat at rest. Integrate the rotated steps backwards from the fixed turn."""
    d = np.diff(p, axis=0)
    blend = 1.0 - smooth(np.clip((np.arange(len(p)) - 8.0) / 115.0, 0.0, 1.0))
    angle = 0.0
    h = yaw(q[0])
    for _ in range(25):
        a = blend * angle
        mid = (a[1:] + a[:-1]) / 2
        c, t = np.cos(mid), np.sin(mid)
        dx, dy = d.T
        delta = np.column_stack([dx * c - dy * t, dx * t + dy * c])
        pos = np.vstack([p[-1] - delta[::-1].cumsum(axis=0)[::-1], p[-1]])
        diff = center - pos[0]
        error = np.arctan2(diff[1], diff[0]) - h - angle
        if abs(error) < 1.0e-8:
            return pos, yaw_rotate(q, a)
        angle += error
    raise ValueError("Could not align the standing heading with the chair")


def join(walk, sit, center):
    if (
        sit["fps"].item() != FPS
        or walk["fps"].item() != FPS
        or not np.array_equal(walk["joint_names"], sit["joint_names"])
        or len(sit["joint_pos"]) != 111
        or len(walk["joint_pos"]) <= LAST
    ):
        raise ValueError("Expected the paired 50 Hz T3 walk and 111-frame seat reference")
    before = {k: walk[k][FIRST : LAST + 1].astype(float) for k in ("body_pos_w", "body_quat_w", "joint_pos")}
    p = before["body_pos_w"][:, 0, :2]
    q = before["body_quat_w"][:, 0]
    angle = yaw(sit["body_quat_w"][0, 0].astype(float)) - yaw(q[-1])
    c, t = np.cos(angle), np.sin(angle)
    p[:] = (p - p[-1]) @ np.array([[c, t], [-t, c]]) + sit["body_pos_w"][0, 0, :2]
    q[:] = yaw_rotate(q, angle)
    p[:], q[:] = face_center(p, q, np.asarray(center))
    # Keep quaternion interpolation on the short arc.
    q[:] *= np.r_[1.0, np.cumprod(np.where((q[1:] * q[:-1]).sum(1) < 0, -1.0, 1.0))][:, None]
    if q[-1] @ sit["body_quat_w"][0, 0] < 0:
        q *= -1.0
    result = {}
    for k, a in before.items():
        b = sit[k]
        w = smooth(np.linspace(0, 1, 21)).reshape((-1,) + (1,) * (a.ndim - 1))
        a[-21:] += (b[0] - a[-21:]) * w
        if k == "body_quat_w":
            a /= np.linalg.norm(a, axis=-1, keepdims=True)
        result[k] = np.concatenate(
            [a[:1].repeat(HOLD, axis=0), a[:-1], b, b[-1:].repeat(SETTLE, axis=0)]
        ).astype(np.float32)
        np.testing.assert_array_equal(result[k][JOIN : JOIN + len(b)], b)
    mask = sit["source_seat_contact"].reshape(-1).astype(bool)
    if not mask[-1]:
        raise ValueError("The final frame must be seated")
    result.update(
        fps=sit["fps"],
        joint_names=sit["joint_names"],
        source_seat_contact=np.r_[np.zeros(JOIN, bool), mask, np.ones(SETTLE, bool)],
    )
    return result


def lift_floor(gap):
    """Minimize the vertical correction and its acceleration, keeping all sit frames fixed."""
    from scipy.optimize import minimize

    lower = np.maximum(0.0002 - gap[:JOIN], 0.0)
    bounds = lower[HOLD:].copy()
    bounds[0] = lower[: HOLD + 1].max()

    def expand(v):
        return np.r_[np.full(HOLD, v[0]), v, np.zeros(len(gap) - JOIN)]

    def objective(v):
        z = expand(v)
        acc = np.diff(z, n=2)
        cost = z @ z + 25.0 * (acc @ acc)
        grad = 2 * z + 50.0 * np.diff(np.pad(acc, (2, 2)), n=2)
        grad[HOLD] += grad[:HOLD].sum()
        return cost, grad[HOLD:JOIN]

    result = minimize(
        objective,
        bounds,
        jac=True,
        method="L-BFGS-B",
        bounds=[(v, None) for v in bounds],
        options={"ftol": 1e-14, "gtol": 1.0e-8, "maxiter": 1200},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return expand(result.x)


def poses(clip, robot):
    q = np.c_[clip["body_pos_w"][:, 0, :], clip["body_quat_w"][:, 0, :], clip["joint_pos"]].astype(float)
    if (
        clip["joint_names"].tolist() != list(robot.joint_names)
        or clip["fps"].item() != FPS
        or len(q) not in (chair.FRAMES, JOIN + 111 + SETTLE)
        or not np.isfinite(q).all()
        or not np.allclose(np.linalg.norm(q[:, 3:7], axis=1), 1)
    ):
        raise ValueError("Expected finite T3_27 chair poses and unit quaternions")
    return q


def clearances(model, pose):
    data = mj.MjData(model)
    parts = [i for i in range(model.ngeom) if model.geom(i).name.endswith("_collision")]
    seat = [model.geom(f"step_{i}").id for i in range(6)]
    floor = model.geom("terrain").id
    gaps = np.empty((len(pose), 2))
    for i, q in enumerate(pose):
        data.qpos[:] = q
        mj.mj_forward(model, data)
        gaps[i, 0] = min(mj.mj_geomDistance(model, data, k, floor, 0.25, None) for k in parts)
        gaps[i, 1] = min(mj.mj_geomDistance(model, data, k, j, 0.25, None) for k in parts for j in seat)
    return gaps


def prepare(folder=None, source=None):
    robot = get_robot("t3_27dof")
    if folder is None:
        if source is not None:
            raise ValueError("Specify a new output directory to build the legacy reference")
        folder, _ = chair.builtin()
    if source is not None and folder.exists():
        raise FileExistsError(f"Choose a new output directory, or omit --build to replay {folder}")
    root = source if source is not None else folder
    boxes = json.loads((root / "terrain.json").read_text())["sit_chair" if source is not None else TURN]
    model = build_model(robot, [(b[:3], b[3:6]) for b in boxes])
    if source is not None:
        with np.load(source / (WALK + ".npz")) as walk, np.load(source / "sit_chair.npz") as sit:
            clip = join(walk, sit, boxes[0][:2])
        gaps = clearances(model, poses(clip, robot))
        clip["body_pos_w"][:, 0, 2] += lift_floor(gaps[:, 0])
        pose = poses(clip, robot)
        gaps = clearances(model, pose)
        if (
            gaps.min() < 0
            or gaps[:JOIN, 1].min() < 0.002
            or gaps[-1, 1] > 0.004
            or (pose[:, 7:] < model.jnt_range[1:, 0] - 0.001).any()
            or (pose[:, 7:] > model.jnt_range[1:, 1] + 0.001).any()
        ):
            raise ValueError("Unsafe reference geometry or joint range")
        folder.mkdir(parents=True)
        np.savez(folder / (TURN + ".npz"), **clip)
        (folder / "terrain.json").write_text(json.dumps({TURN: boxes}, indent=2) + "\n")
    else:
        with np.load(folder / (TURN + ".npz")) as clip:
            pose = poses(clip, robot)
    for i in range(6):
        model.geom(f"step_{i}").rgba[:3] = [0.94, 0.52, 0.16] if i in (0, 5) else [0.21, 0.33, 0.41]
    return model, pose


def camera(q):
    f = np.clip((np.linalg.norm(q[:2]) - 0.16) / 3.26, 0.0, 1.0)
    return np.array([0.45 * max(q[0], 0) - 0.14, 0.46 * q[1], 0.725]), 2.68 + 1.64 * f


def show(model, pose):
    import glfw as gl

    quick = len(pose) == chair.FRAMES
    walk, turn, sit, seated = (
        (chair.WALK_START, chair.TURN_START, chair.SIT_START, chair.CONTACT_START)
        if quick else (HOLD, 266, JOIN, JOIN + 78)
    )
    title = "Quick turn v2" if quick else "Legacy turn"
    data = mj.MjData(model)
    if not gl.init():
        raise RuntimeError("GLFW requires a desktop. Use --headless to check the data alone.")
    win = gl.create_window(
        1360, 790, f"T3_27   |   REFERENCE MOTION   |   {title}", None, None
    )
    if not win:
        gl.terminate()
        raise RuntimeError("Cannot open the T3 reference viewer")
    gl.make_context_current(win)
    gl.swap_interval(1)
    scene = mj.MjvScene(model, maxgeom=2000)
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    cam = mj.MjvCamera()
    cam.azimuth = 114.0
    cam.elevation = -15.0
    ctx = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150)
    pos = 0.0
    paused = False
    rate = 1.0
    zoom = 1.0
    last = None
    offset = 0.0
    centers = np.stack([camera(q)[0] for q in pose])
    dist = np.array([camera(q)[1] for q in pose])

    def blur(v):
        return np.convolve(np.pad(v, (14, 14), "edge"), np.hanning(29) / 14.0, "valid")

    centers = np.stack([blur(v) for v in centers.T], 1)
    dist = blur(dist)

    def key(w, k, scan, action, mods):
        nonlocal pos, paused, rate, zoom, offset
        if action == gl.RELEASE:
            return
        if k == gl.KEY_SPACE:
            paused = not paused
        if k == gl.KEY_ESCAPE:
            gl.set_window_should_close(win, 1)
        if k in [gl.KEY_R, gl.KEY_HOME]:
            pos = 0.0
            paused = False
        if k == gl.KEY_C:
            pos = float(turn - 30)
            paused = False
        if k == gl.KEY_SLASH:
            rate = 1 if rate == 0.35 else 0.35
        if k in [gl.KEY_LEFT, gl.KEY_RIGHT]:
            paused = True
            pos = (int(pos) + (1 if k == gl.KEY_RIGHT else -1)) % len(pose)
        if k in (gl.KEY_A, gl.KEY_D):
            offset += 5 if k == gl.KEY_A else -5
        if k == gl.KEY_T:
            offset = 0.0
            zoom = 1.0

    def scroll(w, x, y):
        nonlocal zoom
        zoom = float(np.clip(zoom * 1.08**-y, 0.42, 2.5))

    gl.set_key_callback(win, key)
    gl.set_scroll_callback(win, scroll)
    try:
        while not gl.window_should_close(win):
            gl.poll_events()
            now = time.monotonic()
            if last is not None and not paused:
                pos = (pos + min(0.05, now - last) * FPS * rate) % len(pose)
            last = now
            i = int(pos)
            data.qpos[:] = pose[i]
            mj.mj_forward(model, data)
            cam.lookat[:] = centers[i]
            cam.distance = dist[i] * zoom
            cam.azimuth = 114.0 + offset
            rect = mj.MjrRect(0, 0, *gl.get_framebuffer_size(win))
            mj.mjv_updateScene(model, data, opt, None, cam, mj.mjtCatBit.mjCAT_ALL, scene)
            mj.mjr_render(rect, scene, ctx)
            stage = (
                "STAND"
                if i < walk
                else "WALK"
                if i < turn
                else "TURN"
                if i < sit
                else "SIT DOWN"
                if i < seated
                else "SEATED"
            )
            mj.mjr_overlay(
                mj.mjtFont.mjFONT_NORMAL,
                mj.mjtGridPos.mjGRID_TOPLEFT,
                rect,
                "T3_27    /    REFERENCE MOTION    /    " + stage,
                f"{pos / FPS:.2f} s   |   {i + 1} / {len(pose)}",
                ctx,
            )
            mj.mjr_overlay(
                mj.mjtFont.mjFONT_NORMAL,
                mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                rect,
                "Space  Pause    R  Replay    C  Turn    /  Slow    Left / Right  Frame    A / D  Orbit    Wheel  Zoom    Esc  Close",
                "",
                ctx,
            )
            gl.swap_buffers(win)
    finally:
        ctx.free()
        gl.destroy_window(win)
        gl.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, help="Override the built-in quick turn with a clip folder")
    parser.add_argument("--build", type=Path, help="Reproduce the old slow turn from the velocity library")
    parser.add_argument("--headless", action="store_true", help="Check the data without opening a window")
    args = parser.parse_args()
    model, pose = prepare(args.folder, args.build)
    print(f"{len(pose)} frames, {len(pose) / FPS:.2f} s at {FPS} Hz")
    if not args.headless:
        show(model, pose)
