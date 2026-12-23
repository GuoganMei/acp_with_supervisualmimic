"""Record the four matched contact-only policies. Verify every final position against evaluation."""
import argparse
import hashlib
from pathlib import Path
import subprocess
from types import SimpleNamespace

if __package__:
    from .compare_acp_stage2 import CONFIG, REPORT, ROOT, read
    from .record_acp_tasks import ACCENT, BG, FPS, SUB, TEXT, VIOLET, Player, Scene, font
else:
    from compare_acp_stage2 import CONFIG, REPORT, ROOT, read
    from record_acp_tasks import ACCENT, BG, FPS, SUB, TEXT, VIOLET, Player, Scene, font

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
import torch

GROUPS = ("base", "A", "B", "C")
LABELS = ("基线    仅接触分支", "A    冻结解码器", "B    双分支混训", "C    固定参考教师")
COLORS = ("#d6e1f3", "#ffc675", "#74ccff", "#91e3a5")
W, H, VW, VH = 1920, 1080, 936, 424
TESTS = (("free_flat", 2, 0, 500, "平地直行"),
         ("free_box", 2, 1, 750, "翻越 58 cm 箱体"),
         ("free_stairs", 3, 2, 750, "上 6 级楼梯   ·   每级 15 cm"))
COURSE = (("course", 0, 2, 1350, "连续路线   ·   翻箱后上楼"),)


def load_runs(iteration, course):
    cfg = read(CONFIG)
    selected = read(REPORT / "comparison.json") if iteration == "best" else None
    players, trials = [], []
    for g in GROUPS:
        n = selected[g]["selected"] if selected else int(iteration)
        d = read(REPORT / "raw" / f"{g}_{n}.json.gz")["course" if course else "tasks"]
        f = ROOT / "logs/acp" / cfg["groups"][g]["run"] / f"ckpt_{n:06}.pt"
        if d["iteration"] != n or hashlib.sha256(f.read_bytes()).hexdigest() != d["sha256"]:
            raise ValueError(f"Unexpected checkpoint for {g}")
        p = Player(SimpleNamespace(ckpt=f, clips=None, acp_free=True, clip=None, start_frame=0,
                                   terrain="course" if course else "flat", acp_encoder="contact"))
        assert p.planner is not None and p.stage == 2 and p.variant_label.strip() == ("" if g == "base" else g)
        players.append(p)
        trials.append(d["trials"])
    return players, trials


def positions(i):
    return 16+(i % 2)*(VW+16), 62+(i//2)*476


def scene_frames(players, views, rows, duration, title):
    base = Image.new("RGB", (W, H), BG)
    pen = ImageDraw.Draw(base)
    head, label, value, small = font(31, True), font(25, True), font(22), font(20)
    pen.text((22, 30), title, anchor="lm", font=head, fill=TEXT)
    speed = rows[0]["stick_speed"]
    pen.text((W-22, 30), f"T3_27     /     ACP 第二阶段     /     直推 {speed:.2f} m/s     /     无转向修正",
             anchor="rm", font=label, fill=SUB)
    for i, p in enumerate(players):
        x, y = positions(i)
        pen.rectangle((x, y, x+VW-1, y+42), fill="#1e2d43")
        pen.rectangle((x, y, x+6, y+42), fill=COLORS[i])
        pen.text((x+18, y+20), LABELS[i], anchor="lm", font=label, fill=COLORS[i])
        pen.text((x+335, y+20), f"{p.iteration:,} 轮", anchor="lm", font=value, fill=TEXT)
    pen.rectangle((23, 1026, 40, 1043), outline=VIOLET, width=3)
    pen.text((53, 1034), "规划接触", anchor="lm", font=small, fill=TEXT)
    pen.line((173, 1035, 193, 1035), fill=ACCENT, width=3)
    pen.line((183, 1025, 183, 1045), fill=ACCENT, width=3)
    pen.text((203, 1034), "实测接触", anchor="lm", font=small, fill=TEXT)
    pen.text((W//2, 1034), "理想高程    /    自主规划    /    无参考动作    /    1× 实时",
             anchor="mm", font=small, fill=SUB)
    ended = [False]*4
    for tick in range(2, duration+1, 2):
        frame = base.copy()
        pen = ImageDraw.Draw(frame)
        for i, (p, view) in enumerate(zip(players, views, strict=True)):
            x, y = positions(i)
            for _ in range(2):
                if not ended[i]:
                    if not p.step():
                        raise RuntimeError("Unexpected end of scene")
                    ended[i] = p.data.qpos[2] < .28
            frame.paste(view.render(), (x, y+43))
            pos = p.data.qpos
            pen.text((x+VW-14, y+20), f"前进 {pos[0]:z.2f} m      横偏 {pos[1]:+z.2f} m",
                     anchor="rm", font=value, fill=SUB)
            if tick == duration or ended[i]:
                trial = rows[i]
                np.testing.assert_allclose(pos[:3], trial["end"], rtol=0, atol=5.1e-5)
                assert p.f == trial["ticks"]
                passed = trial["passed"]
                status = "通过" if passed else ("跌倒" if ended[i] else "未通过")
                pen.rounded_rectangle((x+15, y+58, x+125, y+105), radius=8, fill="#095146" if passed else "#87382b")
                pen.text((x+70, y+80), status, anchor="mm", font=label, fill=TEXT)
        pen.text((W-20, 1034), f"{tick/50:.2f}   /   {duration/50:.0f} s", anchor="rm", font=label, fill=TEXT)
        pen.rectangle((16, 1062, W-16, 1068), fill="#374963")
        pen.rectangle((16, 1062, 16+(W-32)*tick/duration, 1068), fill=ACCENT)
        yield frame
    # An extra second to read the final tabulation for each scene.
    for _ in range(FPS):
        yield frame


@torch.inference_mode()
def render(iteration, course, output):
    torch.set_num_threads(1)
    players, trials = load_runs(iteration, course)
    output.parent.mkdir(exist_ok=True, parents=True)
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-n", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-vcodec", "libx264",
           "-threads", "2", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags",
           "+faststart", str(output)]
    gl = mj.GLContext(VW, VH)
    gl.make_current()
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for key, index, kind, duration, title in (COURSE if course else TESTS):
                rows = [t[key][index] for t in trials]
                for player, row in zip(players, rows, strict=True):
                    player.box = kind
                    player.index = player.clips[kind].index(row["clip"])
                    player.speed = row["stick_speed"]
                    player.load(0)
                views = [Scene(p, VW, VH) for p in players]
                for view in views:
                    view.camera.elevation = -23.5
                    view.camera.distance = 3.02
                try:
                    for frame in scene_frames(players, views, rows, duration, title):
                        proc.stdin.write(frame.tobytes())
                    print(key, [r["passed"] for r in rows], flush=True)
                finally:
                    for view in views:
                        view.ctx.free()
        if proc.returncode:
            raise RuntimeError(f"Video encoder exited {proc.returncode}")
    finally:
        gl.free()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iteration", default="8000", help="Matched checkpoint or best")
    parser.add_argument("--course", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.iteration, args.course, args.output)
