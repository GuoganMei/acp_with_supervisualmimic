"""Play the actual closed-loop trajectories recorded by partymimic.evaluate --record."""
import argparse
import json
from pathlib import Path
import time

import glfw as gl
import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d

from play import Display
from xy_overlay import XYOverlay


def load_clips(directory):
    terrain = json.loads((directory/"clips/terrain.json").read_text())
    with np.load(directory/"rollout.npz") as data:
        poses = np.concatenate([data["root_p"], data["root_quat"], data["q"]], axis=-1)
        clips = []
        for i, name in enumerate(data["names"]):
            valid = data["alive"][:, i]
            pose = poses[valid, i]
            target = data["ref_root_p"][data["f"][valid, i]]
            boxes = np.asarray(terrain[name])
            if not len(pose) or not len(boxes):
                raise ValueError(f"Missing trajectory or steps for {name}")
            ground = np.zeros(len(pose))
            for x, y, z, hx, hy, hz, yaw in boxes:
                c, s = np.cos(yaw), np.sin(yaw)
                for points in (pose, target):
                    dx, dy = points[:, 0]-x, points[:, 1]-y
                    inside = (abs(c*dx+s*dy) <= hx) & (abs(c*dy-s*dx) <= hy)
                    ground[inside] = np.maximum(ground[inside], z+hz)
            clips.append((name, pose, target, boxes, ground, gaussian_filter1d(pose[:, :3], 7, axis=0)))
    return clips


def add_steps(scene, boxes):
    for i, box in enumerate(boxes):
        x, y, z, hx, hy, hz, yaw = box
        c, s = np.cos(yaw), np.sin(yaw)
        mat = np.array([c,-s,0, s,c,0, 0,0,1])
        color = [.36,.49,.61,1] if i%2 else [.47,.60,.72,1]
        mj.mjv_initGeom(scene.geoms[scene.ngeom], mj.mjtGeom.mjGEOM_BOX, box[3:6], box[:3], mat, color)
        scene.ngeom += 1


def run(window, display, clips, encoder):
    display.follow = False
    display.camera.distance = 3.75
    display.camera.azimuth = -27
    display.camera.elevation = -17
    display.xy = XYOverlay("Stair ref")
    index, frame, last = 0, 0., -1
    speed, paused = 1., False

    def key(win, k, scancode, action, mods):
        nonlocal index, frame, last, speed, paused
        if action != gl.PRESS:
            return
        if k == gl.KEY_ESCAPE:
            gl.set_window_should_close(win, True)
        elif k in (gl.KEY_SPACE, gl.KEY_P):
            paused = not paused
        elif k in (gl.KEY_LEFT, gl.KEY_RIGHT, gl.KEY_R):
            index = (index + (k == gl.KEY_RIGHT) - (k == gl.KEY_LEFT)) % len(clips)
            frame, last = 0., -1
        elif k in (gl.KEY_UP, gl.KEY_DOWN):
            speed = min(2., max(.25, speed*(2 if k == gl.KEY_UP else .5)))
        elif k == gl.KEY_T:
            display.xy.trails = not display.xy.trails
        elif k == gl.KEY_V:
            display.xy.markers = not display.xy.markers
        elif k == gl.KEY_C:
            display.follow = not display.follow
            if not display.follow:
                display.camera.azimuth = -27

    gl.set_key_callback(window, key)
    previous = time.monotonic()
    while not gl.window_should_close(window):
        gl.poll_events()
        now = time.monotonic()
        if not encoder and not paused and last >= 0:
            frame += min(.1, now-previous)*speed*50
        previous = now
        if frame >= len(clips[index][1]):
            if encoder and index == len(clips)-1:
                break
            index, frame, last = (index+1)%len(clips), 0., -1
        name, pose, target, boxes, ground, center = clips[index]
        j = int(frame)
        for f in range(last+1, j+1):
            display.xy.update(pose[f,:2], target[f,:2], reset=f==0, ground=ground[f])
        last = j
        display.update(pose[j])
        display.camera.lookat[:] = center[j]
        rect = mj.MjrRect(0,0,*gl.get_framebuffer_size(window))
        scene, ctx = display.scene, display.context
        mj.mjv_updateScene(display.model, display.data, display.opt, None, display.camera, mj.mjtCatBit.mjCAT_ALL, scene)
        scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        add_steps(scene, boxes)
        display.xy.draw_scene(scene)
        mj.mjr_render(rect, scene, ctx)
        pace = "Very slow" if "very_slow" in name else "Slow" if "slow" in name else "Normal"
        height = (boxes[:,2]+boxes[:,5]).max()
        status = "Paused" if paused else f"{speed:g}x"
        title = (f"T3 XY   /   Stairs up   {index+1} of {len(clips)}   /   {pace}\n"
                 f"{len(boxes)} steps    {height:.2f} m rise    {j/50:.2f} / {len(pose)/50:.2f} s    {status}")
        mj.mjr_overlay(0,mj.mjtGridPos.mjGRID_TOPLEFT,rect,title,"",ctx)
        if not encoder:
            help_text = ("Space  Pause    Left/Right  Clip    Up/Down  Speed    R  Restart    Esc  Exit\n"
                         "C  Camera    Drag  Orbit    Wheel  Zoom    T  Trails    V  XY vector")
            mj.mjr_overlay(0,mj.mjtGridPos.mjGRID_BOTTOMLEFT,rect,help_text,"",ctx)
        display.xy.draw_panel(rect,ctx)
        if encoder:
            pixels = np.empty((rect.height,rect.width,3),dtype=np.uint8)
            mj.mjr_readPixels(pixels,None,rect,ctx)
            encoder.send(pixels[::-1].tobytes())
            frame += 2
        else:
            gl.swap_buffers(window)
            gl.wait_events_timeout(.03 if paused else .004)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--video", type=Path)
    args = parser.parse_args()
    clips = load_clips(args.directory)
    model = mj.MjModel.from_xml_path(str(args.directory.parent/"source/assets/t3_27dof/t3_27.xml"))
    if not gl.init():
        raise RuntimeError("GLFW initialization failed")
    encoder = display = None
    try:
        gl.window_hint(gl.VISIBLE, not bool(args.video))
        win = gl.create_window(1280,800,"T3 | PartyMimic XY | Stairs up",None,None)
        if not win:
            raise RuntimeError("Unable to open MuJoCo window")
        gl.make_context_current(win)
        gl.swap_interval(0 if args.video else 1)
        display = Display(win, model)
        if args.video:
            import imageio_ffmpeg as ff
            encoder = ff.write_frames(str(args.video),gl.get_framebuffer_size(win),fps=25,codec="libx264",
                                      quality=8,output_params=["-preset","veryfast","-movflags","+faststart"])
            encoder.send(None)
        run(win,display,clips,encoder)
    finally:
        if encoder:
            encoder.close()
        if display:
            display.context.free()
        gl.terminate()


if __name__ == "__main__":
    main()
