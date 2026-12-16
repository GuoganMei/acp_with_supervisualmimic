"""Local, interactive T3 motion review. No policy or physics integration."""
import argparse
import json
from pathlib import Path
from queue import SimpleQueue
import random
import time

import mujoco as mj
import numpy as np
import viser

ROOT = Path(__file__).resolve().parents[1]
LABELS = dict(side_left="左侧移", side_right="右侧移", strafe="横拨", forward="前进", reverse="后退",
              arc_left="前进左转", arc_right="前进右转", s_curve="S 弯", pivot="原地转向", target_turn="定角转身",
              settle="等待转身", approach="接近", stop="急停", restart="急启", idle="停留", change_speed="变速",
              neutral="回中", release="松杆", Y="切换模式")


def read_motion(root, record, names):
    with np.load(root/record["file"]) as d:
        order = d["joint_names"].tolist()
        pose = np.column_stack((d["body_pos_w"][:, 0], d["body_quat_w"][:, 0],
                                d["joint_pos"][:, [order.index(n) for n in names]]))
        fps = float(d["fps"].item())
    inputs = None
    if "input" in record and (root/record["input"]).is_file():
        with np.load(root/record["input"]) as d:
            inputs = d["pad"], d["control"]
    return pose, fps, inputs


def follow_heading(quat, fps):
    """Smooth unwrapped pelvis yaw over clip time, independent of seek order and playback speed."""
    w, x, y, z = quat.astype(float).T
    yaw = np.unwrap(np.arctan2(2*(w*z + x*y), 1-2*(y*y + z*z)))
    sigma = .16 * fps
    radius = int(np.ceil(3*sigma))
    weights = np.exp(-.5*(np.arange(-radius, radius+1)/sigma)**2)
    return np.convolve(np.pad(yaw, radius, mode="edge"), weights/weights.sum(), mode="valid")


def world_transform(x, y, heading):
    # Transform the robot, grid and route together. Keep the pelvis centered without
    # overwriting the user's orbit/zoom on every frame.
    c, s = np.cos(heading), np.sin(heading)
    return (-c*x-s*y, s*x-c*y, 0.), (np.cos(heading/2), 0., 0., -np.sin(heading/2))


def display_mesh(vertices, faces, cell):
    """Cluster nearby vertices only for drawing, retaining MuJoCo FK and the source meshes."""
    if not cell:
        return vertices, faces
    _, inv = np.unique(np.round(vertices/cell), axis=0, return_inverse=True)
    inv = inv.ravel()
    centers = np.column_stack([np.bincount(inv, weights=v) for v in vertices.T]) / np.bincount(inv)[:, None]
    triangles = inv[faces]
    a, b, c = triangles.T
    return centers.astype(np.float32), triangles[(a != b) & (b != c) & (a != c)].astype(np.uint32)


def scene(server, model, cell):
    world = server.scene.add_frame("/world", show_axes=False)
    server.scene.add_grid("/world/grid", width=220, height=220, cell_size=.25, section_size=1,
                          cell_color=(199, 209, 218), section_color=(147, 169, 186), fade_distance=14)
    handles = {}
    seen = set()
    for i in range(model.ngeom):
        g = model.geom(i)
        if g.group[0] != 1 or g.type[0] != mj.mjtGeom.mjGEOM_MESH:
            continue
        key = (int(g.bodyid[0]), int(g.dataid[0]), *g.pos, *g.quat)
        if key in seen:
            continue
        seen.add(key)
        mesh = model.mesh(int(g.dataid[0]))
        v, f = int(mesh.vertadr[0]), int(mesh.faceadr[0])
        name = model.body(int(g.bodyid[0])).name
        color = (39, 122, 161) if name.startswith("left") else (220, 119, 57) if name.startswith("right") else (66, 83, 104)
        handles[i] = server.scene.add_mesh_simple(
            f"/world/T3/{i}", *display_mesh(model.mesh_vert[v:v+mesh.vertnum[0]], model.mesh_face[f:f+mesh.facenum[0]], cell),
            color=color, cast_shadow=False, receive_shadow=False)
    return world, handles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT/"data/mm_flat_50h")
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--port", type=int, default=8086)
    parser.add_argument("--light-mesh", action="store_true")
    args = parser.parse_args()
    root = args.data.resolve()
    if root.name == "clips":
        root = root.parent
    records = json.loads((root/"index.json").read_text())["clips"]
    if not records or args.count < 1:
        parser.error("Need at least one clip")
    rng = random.Random(args.seed)
    model = mj.MjModel.from_xml_path(str(ROOT/"assets/t3_27dof/t3_27.xml"))
    names = [model.joint(i).name for i in range(1, model.njnt)]
    data = mj.MjData(model)
    server = viser.ViserServer(host="127.0.0.1", port=args.port, label="T3 · Motion review")
    gui = server.gui
    gui.configure_theme(show_logo=False, show_share_button=False,
                        control_width="large", brand_color=(19, 122, 138))
    gui.main_panel.dock_right()
    world, meshes = scene(server, model, .008 if args.light_mesh else 0)

    actions = SimpleQueue()
    gui.add_markdown(f"### T3 · 平地动作回放\n共 {len(records):,} 条　·　蓝色左肢 / 橙色右肢")
    def sample():
        return {f'{c.get("index", i):05d}  ·  {c["frames"]} 帧': c
                for i, c in enumerate(rng.sample(records, min(args.count, len(records))))}

    choices = sample()
    select = gui.add_dropdown("样本", list(choices))
    switch = gui.add_button_group("切换", ["上一条", "随机重抽", "下一条"])
    switch.on_click(lambda e: actions.put(e.target.value))
    status = gui.add_markdown("加载中")
    progress = gui.add_slider("进度 / 帧", min=0, max=next(iter(choices.values()))["frames"]-1,
                              step=1, initial_value=0)
    @progress.on_update
    def scrub(e):
        if e.client is not None:
            actions.put(int(e.target.value))

    buttons = gui.add_button_group("回放", ["上一帧", "播放 / 暂停", "下一帧"])
    buttons.on_click(lambda e: actions.put(e.target.value))
    speed = gui.add_dropdown("播放速度", ["0.1×", "0.25×", "0.5×", "0.75×", "1×", "1.5×", "2×", "4×"], initial_value="1×")
    loop = gui.add_checkbox("循环当前片段", True)
    trace = gui.add_checkbox("显示行走轨迹", True)
    follow = gui.add_checkbox("机器人后方跟随", True)

    def reset_camera(client):
        client.camera.up_direction = (0, 0, 1)
        client.camera.position = (-2.45, 0, 1.58) if follow.value else (1.28, -1.72, 1.23)
        client.camera.look_at = (0, 0, .84)

    server.on_client_connect(reset_camera)
    following = follow.value
    reset = gui.add_button("重置视角")
    reset.on_click(lambda e: reset_camera(e.client))
    info = gui.add_markdown("")
    gui.add_markdown("拖动进度条可暂停定位。左键旋转，滚轮缩放，右键平移。")
    playing, cursor = False, 0.
    current = path = None
    last_ui = 0.
    previous = time.monotonic()
    last = None
    while True:
        time.sleep(.01)
        now = time.monotonic()
        dt, previous = now-previous, now
        seek = False
        while not actions.empty():
            action = actions.get()
            if action == "随机重抽":
                choices = sample()
                select.options = list(choices)
                select.value = next(iter(choices))
            elif action in ("上一条", "下一条"):
                keys = list(choices)
                select.value = keys[(keys.index(select.value)+(1 if action == "下一条" else -1)) % len(keys)]
            elif action == "播放 / 暂停":
                playing = not playing
                if playing and cursor >= progress.max:
                    cursor = 0.
            else:
                seek = True
                playing = False
                cursor = action if isinstance(action, int) else int(cursor)+(1 if action == "下一帧" else -1)
                cursor = min(progress.max, max(0, cursor))
        record = choices.get(select.value)
        if record is None:
            continue
        if current is not record:
            current = record
            pose, fps, inputs = read_motion(root, record, names)
            headings = follow_heading(pose[:, 3:7], fps)
            progress.max = len(pose)-1
            cursor, dt, last = 0., 0., None
            points = pose[::5, :3].copy()
            points[:, 2] = .008
            if path is not None:
                path.remove()
            path = server.scene.add_line_segments("/world/route", np.stack((points[:-1], points[1:]), axis=1),
                                                   colors=(14, 162, 139), thickness=.019)
        path.visible = trace.value
        if playing and server.get_clients():
            cursor += dt*fps*float(speed.value[:-1])
            if cursor >= len(pose):
                if loop.value:
                    cursor %= len(pose)
                else:
                    cursor, playing = len(pose)-1, False
        frame = int(cursor)
        if following != follow.value:
            following = follow.value
            for client in server.get_clients().values():
                reset_camera(client)
            last = None
        if not seek and last == (frame, playing, speed.value):
            continue
        last = frame, playing, speed.value
        data.qpos[:] = pose[frame]
        mj.mj_forward(model, data)
        with server.atomic():
            world.position, world.wxyz = world_transform(
                pose[frame, 0], pose[frame, 1], headings[frame] if following else 0.)
            for i, handle in meshes.items():
                quat = np.empty(4)
                mj.mju_mat2Quat(quat, data.geom_xmat[i])
                handle.position = data.geom_xpos[i].copy()
                handle.wxyz = quat
            if playing and not seek and now-last_ui < .075:
                continue
            last_ui = now
            # Force a final slider echo even if an older playback update was in flight.
            if seek and progress.value == frame:
                progress.value = 0 if frame else 1
            progress.value = frame
            kind = next((k for a, b, k in record.get("events", []) if a <= frame < b), "")
            state = "播放中" if playing else "已暂停"
            status.content = f"**{state}**　{frame/fps:05.2f} / {len(pose)/fps:.2f} s　 ·　{LABELS.get(kind, kind)}"
            if inputs is not None:
                pad, ctl = inputs[0][frame], inputs[1][frame]
                mode = ["角速度", "指定朝向", "随方向行走"][int(ctl[3])]
                info.content = (f"**{mode}**　 ·　L2 {pad[4]:.2f}\n\n"
                                f"左杆 ({pad[0]:+.2f}, {pad[1]:+.2f})　右杆 ({pad[2]:+.2f}, {pad[3]:+.2f})\n\n"
                                f"指令速度 ({ctl[0]:+.2f}, {ctl[1]:+.2f}) m/s　偏航 {ctl[2]:+.2f} rad/s")
            else:
                info.content = record["source_motion"]


if __name__ == "__main__":
    main()
