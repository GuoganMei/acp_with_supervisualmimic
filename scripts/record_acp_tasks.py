"""Render continuous MuJoCo trials with the same no-motion Player used in eval_acp_tasks."""
import argparse
import os
from pathlib import Path
from types import SimpleNamespace
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from acp_play import NEXT, REAL, Player, screen_marks
from partymimic.acp.goals import TIMEOUT, TYPES, goal_command

if __package__:
    from .eval_acp_goals import reset_scenario, scenarios
else:
    from eval_acp_goals import reset_scenario, scenarios

BG = "#101927"
TEXT = "#f4f7fc"
SUB = "#c1cde1"
ACCENT = "#67ead7"
VIOLET = "#e490ff"
FPS = 25
H = 900
VIEW_H = 710


def font(size, bold=False):
    weight = "Bold" if bold else "Regular"
    return ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc", size, index=2)


def advance(player, target):
    for _ in range(2):
        cmd = None if target is None else goal_command(player.state(), target[None])[0].numpy()
        if not player.step(cmd):
            raise RuntimeError("Premature end of episode")


class Scene:
    def __init__(self, player, width, height=VIEW_H):
        self.p = player
        self.rect = mj.MjrRect(0, 0, width, height)
        model = player.model
        self.scene = mj.MjvScene(model, maxgeom=1500)
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3:] = 0
        self.ctx = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150)
        mj.mjr_resizeOffscreen(width, height, self.ctx)
        self.camera = mj.MjvCamera()
        self.camera.azimuth = 110.
        self.camera.elevation = -13.
        self.camera.distance = 3.4 if width < 950 else 3.25
        self.center = np.array([.28, 0., .8])
        self.buf = np.empty((height, width, 3), np.uint8)

    def render(self):
        p = self.p
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, self.ctx)
        # Render from an independent data object so recomputing FK cannot affect the episode.
        if not hasattr(self, "data"):
            self.data = mj.MjData(p.model)
        d = self.data
        d.qpos[:] = p.data.qpos
        d.mocap_pos[:] = p.data.mocap_pos
        d.mocap_quat[:] = p.data.mocap_quat
        mj.mj_forward(p.model, d)
        goal = np.array([d.qpos[0]+.37, d.qpos[1], .76 + .75 * (d.qpos[2]-.83)])
        self.center += .28 * (goal-self.center)
        self.camera.lookat[:] = self.center
        mj.mjv_updateScene(p.model, d, self.opt, None, self.camera, mj.mjtCatBit.mjCAT_ALL, self.scene)
        self.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        mj.mjr_render(self.rect, self.scene, self.ctx)
        markers = [(v, NEXT) for v in p.predicted]
        markers.extend((v, REAL) for v in p.actual[p.load_n > 1.])
        screen_marks(self.scene, self.rect, markers)
        mj.mjr_readPixels(self.buf, None, self.rect, self.ctx)
        if np.ptp(self.buf) < 5:
            raise RuntimeError("Blank offscreen frame")
        return Image.fromarray(np.flipud(self.buf).copy())


def render(args):
    torch.set_num_threads(1)
    players = [Player(SimpleNamespace(ckpt=fn, clips=None, acp_free=True, terrain="course" if args.course else "flat",
                                      clip=None, start_frame=0, acp_encoder="contact"))
               for fn in args.ckpt]
    count = len(players)
    width = 1600 if count == 2 else 1440
    vw = (width-12*(count+1))//count
    title, label, small = font(30, True), font(23, True), font(21)
    gl = mj.GLContext(vw, VIEW_H)
    gl.make_current()
    out = args.output
    out.parent.mkdir(exist_ok=True, parents=True)
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-n", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", f"{width}x{H}", "-r", str(FPS), "-i", "-", "-vcodec", "libx264",
           "-threads", "3", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags",
           "+faststart", str(out)]
    cases = [(0, "flat", "平地直行", args.flat, 500), (1, "box58", "翻越 58 cm 箱体", args.box, 750),
             (2, f"stairs_{args.rise}", f"上楼梯   /   6 级 × {args.rise} cm", args.stairs, 750)]
    target = None
    if args.goal:
        kind = TYPES.index(args.goal)
        _, boxes, target, angle, height, jitter = list(scenarios([args.level], args.seed))[kind]
        if int(target[5]) != kind:
            raise ValueError("Unexpected procedural terrain order")
        task = ("平地", "翻箱", "上楼")[kind]
        cases = [(kind, args.goal, f"目标引导   /   {task}   /   难度 {args.level}", float(target[4]), TIMEOUT)]
    elif args.course:
        cases = [(2, f"stairs_{args.rise}", f"连续行走   /   58 cm 箱体   /   6 级 × {args.rise} cm",
                  args.box, 1350)]
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for number, (kind, name, task, speed, duration) in enumerate(cases, start=1):
                for player in players:
                    if target is None:
                        player.box = kind
                        player.index = player.clips[kind].index(name)
                        player.speed = speed
                        player.load(0)
                    else:
                        reset_scenario(player, boxes, angle, height, jitter)
                views = [Scene(p, vw) for p in players]
                base = Image.new("RGB", (width, H), BG)
                pen = ImageDraw.Draw(base)
                pen.text((23, 32), f"{number:02d}    {task}", anchor="lm", font=title, fill=TEXT)
                mode = "手柄直行" if target is None else f"种子 {args.seed}    /    目标巡航"
                pen.text((width-24, 32), f"T3_27    /    {mode} {speed:.2f} m/s    /    理想高程",
                         anchor="rm", font=label, fill=SUB)
                pen.rectangle((28, 838, 44, 854), outline=VIOLET, width=3)
                pen.text((57, 846), "规划接触", anchor="lm", font=small, fill=TEXT)
                pen.line((182, 846, 200, 846), fill=ACCENT, width=3)
                pen.line((191, 837, 191, 855), fill=ACCENT, width=3)
                pen.text((211, 846), "实测接触", anchor="lm", font=small, fill=TEXT)
                pen.text((width//2, 846), "自主规划    /    无动作文件    /    1× 实时",
                         anchor="mm", font=small, fill=SUB)
                for i, player in enumerate(players):
                    pen.text((24+i*(vw+12), 80), f"ACP Stage {player.stage}     {player.iteration:,} 轮",
                             anchor="lm", font=label, fill=ACCENT)
                try:
                    for step in range(0, min(args.ticks or duration, duration), 2):
                        frame = base.copy()
                        pen = ImageDraw.Draw(frame)
                        for i, (p, view) in enumerate(zip(players, views)):
                            advance(p, target)
                            pos = 12+i*(vw+12)
                            frame.paste(view.render(), (pos, 105))
                            metric = f"骨盆高 {p.data.qpos[2]:.2f} m"
                            if target is not None:
                                distance = np.linalg.norm(p.data.qpos[:2] - target[:2].numpy())
                                metric = f"目标距离 {distance:.2f} m"
                            command_label = "指令" if target is None else "前向指令"
                            pen.text((pos+vw-12, 80), f"{command_label} {p.command[0]:.2f} m/s    {metric}",
                                     anchor="rm", font=small, fill=SUB)
                        pen.text((width-23, 846), f"{(step+2)/50:.2f}  /  {duration/50:.0f} s",
                                 anchor="rm", font=label, fill=TEXT)
                        pen.rectangle((12, H-21, width-12, H-15), fill="#344358")
                        pen.rectangle((12, H-21, 12+(width-24)*(step+2)/duration, H-15), fill=ACCENT)
                        proc.stdin.write(frame.tobytes())
                    print(name, [p.data.qpos[:3].round(4).tolist() for p in players], flush=True)
                finally:
                    for view in views:
                        view.ctx.free()
        if proc.returncode:
            raise RuntimeError(f"Video encoder exited with status {proc.returncode}")
    finally:
        gl.free()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ckpt", type=Path, nargs="+")
    parser.add_argument("--flat", type=float, default=.85)
    parser.add_argument("--box", type=float, default=.7)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--course", action="store_true",
                      help="Single uninterrupted run with --box as cruise speed for the entire course")
    mode.add_argument("--goal", choices=TYPES, help="Replay a target-controlled trial from eval_acp_goals.py")
    parser.add_argument("--seed", type=int, default=2719)
    parser.add_argument("--level", type=int, choices=range(10), default=5)
    parser.add_argument("--stairs", type=float, default=.62)
    parser.add_argument("--rise", type=int, default=15, choices=range(10, 21))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ticks", type=int, help="Limit the duration per scene for renderer tests")
    args = parser.parse_args()
    if len(args.ckpt) > 2 or (args.ticks is not None and (args.ticks < 2 or args.ticks % 2)):
        parser.error("One or two checkpoints and an even, positive tick count are required")
    with torch.inference_mode():
        render(args)
