"""Cached ACP controls. Button geometry is shared between drawing and hit testing."""
import re
from pathlib import Path

import glfw as gl
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

if __package__:
    from .play_video import Recorder
else:
    from play_video import Recorder


class TerrainPanel:
    WIDTH = 256
    HEIGHT = 644
    BUTTONS = ((0, (16, 103, 240, 162)), (1, (16, 172, 240, 231)))
    SCAN_RECT = (16, 571, 240, 601)
    RECORD_RECT = (16, 660, 240, 710)

    def __init__(self, *, stairs=False, sit=False, mixed=False, split_stairs=False, recording=None, prediction=None):
        self.split_stairs = split_stairs
        self.recorder = None
        self.capture_pending = False
        if recording is not None:
            log_dir, iteration = recording
            match = re.search(r"acp_stage1_([A-Z])(?:_|/|$)", str(log_dir))
            stage = re.search(r"acp_stage([23])_", str(log_dir))
            group = f"_{match[1]}" if match else f"_S{stage[1]}" if stage else ""
            self.recorder = Recorder(None, 50)
            self.recorder.name = f"ACP{group}_ckpt_{iteration:06d}"
            self.HEIGHT = 750
        # None for ordinary policies, False for old snapshots missing the readout.
        self.prediction = prediction
        self.prediction_buttons = ()
        self.prediction_height = 0
        if prediction is not None:
            self.prediction_height = 76
            self.HEIGHT += self.prediction_height
            l, t, r, b = self.RECORD_RECT
            self.RECORD_RECT = (l, t + self.prediction_height, r, b + self.prediction_height)
            if prediction:
                self.prediction_buttons = ((3, (16, 608, 240, 638)), (1, (16, 643, 125, 673)),
                                           (2, (131, 643, 240, 673)))
        if stairs or sit:
            ids = [0, 1] + ([2] if stairs else []) + ([3] if sit else [])
            if split_stairs:
                ids.insert(ids.index(2)+1, 5)
            if mixed:
                ids.append(4)
            pitch, height = (30, 27) if len(ids) == 5 else (36, 32) if len(ids) == 4 else (49, 42)
            self.BUTTONS = tuple((kind, (16, 98 + pitch*i, 240, 98 + pitch*i + height))
                                 for i, kind in enumerate(ids))
        font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
        self.zh = font.exists()
        self.fonts = {n: ImageFont.truetype(str(font) if self.zh else "DejaVuSans.ttf",
                                           n, index=2 if self.zh else 0) for n in (13, 15, 17, 21)}
        self.width = self.height = 0
        self.cache = None
        self.stair_buttons = []
        self.goal_row = None
        self.policy_row = None

    @staticmethod
    def video_segment(player):
        terrain = ("flat", "box58", "stairs", "sit_chair", "mixed")[player.box]
        if player.box == 2 and getattr(player, "stair_info", None):
            if getattr(player, "name", "").startswith("stairs_down__"):
                terrain = "stairs_down"
            _, count, height, depth = player.stair_info
            terrain += f"_h{height:.1f}_d{depth:.1f}_{count}steps"
        if player.box == 3:
            terrain = player.name
        return player.encoder, terrain

    def toggle_recording(self, player):
        self.segment = self.video_segment(player)
        self.recorder.toggle(*self.segment)

    def capture(self, player, rect, context):
        if not self.capture_pending or self.recorder is None or not self.recorder.active:
            return
        self.capture_pending = False
        # Split only when the next simulated frame actually belongs to a new mode.
        if self.segment != self.video_segment(player):
            self.recorder.stop()
            if self.recorder.error:
                return
            self.toggle_recording(player)
        self.recorder.capture(rect, context)

    def paint(self, box, available, encoder, dual, paused, slow, manual, visible,
              stair_info=None, stair_choices=(), free=False, chair=None, goal_mode=None, scan=False, down_start=None,
              prediction_mask=0, dagger=False):
        image = Image.new("RGB", (self.WIDTH, self.HEIGHT), "#101925")
        draw = ImageDraw.Draw(image)
        white, muted, mint = "#edf4ff", "#a1b5ca", "#56dcc3"

        def tr(zh, en):
            return zh if self.zh else en

        def label(x, y, text, size=15, color=white, anchor="lm"):
            draw.text((x, y), text, font=self.fonts[size], fill=color, anchor=anchor)

        def row(y, title, key, color=white, x=18):
            label(x, y, title, 15, color)
            label(236, y, key, 13, muted, "rm")

        label(18, 32, "T3   /   ACP", 21)
        label(236, 33, tr("暂停", "Paused") if paused else ("0.25×" if slow else "1×"), 15, mint, "rm")
        draw.line((16, 59, 240, 59), fill="#2a394b")
        row(81, tr("典型地形", "Terrain"), "B", muted)
        for target, rect in self.BUTTONS:
            terrain = 2 if target == 5 else target
            y = (rect[1] + rect[3]) // 2
            active = box == terrain
            if terrain == 2 and self.split_stairs:
                descending = bool(stair_info and stair_info[0] >= down_start)
                active = active and descending == (target == 5)
            color = mint if active else (white if available[terrain] else "#657488")
            draw.rounded_rectangle(rect, 9, fill="#153837" if active else "#1e2b3d",
                                   outline=mint if active else "#2a394b", width=2)
            path = [(30, y+8), (39, y+8), (39, y-8), (57, y-8), (57, y+8), (66, y+8)]
            if terrain == 2:
                path = [(30, y+9), (42, y+9), (42, y+2), (54, y+2), (54, y-6), (66, y-6)]
                if target == 5 or (active and down_start is not None and stair_info and stair_info[0] >= down_start):
                    path = [(x, 2*y-py) for x, py in path]
            if terrain == 3:
                path = [(36, y-10), (36, y+10), (36, y), (59, y), (59, y+10)]
            if terrain == 4:
                path = [(30,y+6),(34,y+6),(34,y-4),(41,y-4),(41,y+6),(47,y+6),
                        (47,y+1),(51,y+1),(51,y-4),(61,y-4),(61,y+1),(65,y+1),(65,y+6),(68,y+6)]
            draw.line(path if terrain else (30, y+8, 66, y+8), fill=color, width=2)
            name = (tr("平地行走", "Flat walk"), tr("爬箱子", "Box climb"),
                    tr("纯上楼梯", "Stair ascent"), tr("坐椅子", "Sit down"), tr("混合路线", "Mixed course"))[terrain]
            if terrain == 2 and down_start is not None:
                name = tr("上下楼梯", "Stairs")
                if active and stair_info:
                    name = tr("下楼梯", "Stair descent") if stair_info[0] >= down_start else tr("上楼梯", "Stair ascent")
            if terrain == 2 and self.split_stairs:
                name = tr("下楼梯", "Stair descent") if target == 5 else tr("上楼梯", "Stair ascent")
            label(78, y, name, 17, color)
            if terrain == 1:
                label(218, y, "58 cm", 13, color, "rm")
            if active:
                draw.ellipse((224, y-3, 230, y+3), fill=mint)
        self.stair_buttons = []
        presets = box == 2 and stair_info and stair_choices
        if presets:
            selected, count, height, depth = stair_info
            detail = tr(f"高 {height:.1f}  ·  深 {depth:.1f} cm  ·  {count} 级",
                        f"Rise {height:.1f} / Run {depth:.1f} cm / {count} steps")
            label(128, 254, detail, 13, white, "mm")
            original = [s for s in stair_choices if s[1]]
            heights = [s for s in stair_choices if not s[1]]
            if free:
                label(128, 283, tr("选择踏高，从站姿接近楼梯", "Choose rise and restart"), 13, muted, "mm")
            for line, items in enumerate((original, heights[:6], heights[6:])):
                for col, (index, old, steps, rise) in enumerate(items):
                    pitch = 228 / len(items)
                    left, top = round(16 + col*pitch), 270 + 33*line
                    rect = (left, top, round(16 + (col+1)*pitch)-4, top+28)
                    self.stair_buttons.append((index, rect))
                    active = selected == index
                    draw.rounded_rectangle(rect, 6, fill="#153837" if active else "#1e2b3d",
                                           outline=mint if active else "#33465c", width=1)
                    title = tr(f"原 {steps} 级", f"Orig {steps}") if old else str(rise)
                    if old and down_start is not None:
                        title = ("↓" if index >= down_start else "↑") + str(steps)
                    label((left+rect[2])//2, top+14, title, 15, mint if active else white, "mm")
            label(128, 379, tr("数字为每级踏高（厘米）", "Numbers show rise in cm"), 13, muted, "mm")
            draw.line((16, 395, 240, 395), fill="#2a394b")
        else:
            hint = (tr("从站姿出发，无参考动作输入", "Stand start, no reference") if free else
                    tr("切换时从该片段起点重新播放", "Switching restarts the clip"))
            if chair:
                hint = (tr("走近 · 快转身 · 坐下    [ ] 切换", "Walk / turn / sit    [ ] switch") if chair == "sit_walk_turn"
                        else tr("原地坐下    [ ] 切换", "Sit from standing    [ ] switch"))
            if free and box == 3:
                hint = (tr("选择目标点，无朝向指令", "XY target only") if goal_mode else
                        tr("走近椅子后手动转身", "Approach and turn manually"))
            if box == 4:
                hint = tr("58 cm 翻箱 · 金字塔楼梯 · 顶部坐椅", "58 cm box / Pyramid / Summit chair")
            label(18, 258, hint, 13, muted)
            draw.line((16, 276, 240, 276), fill="#2a394b")
            row(302, tr("当前控制", "Control"), "", muted)
        mode = tr("参考编码器", "Reference encoder") if encoder == "reference" else tr("接触编码器", "Contact encoder")
        if not dual and encoder == "contact":
            mode = tr("接触跟踪器", "Contact tracker")
        if encoder == "planner":
            mode = tr("自主接触规划", "Contact planner")
        policy_y = 413 if presets else 335
        self.policy_row = policy_y if dagger and dual else None
        if dagger:
            mode = (tr("参考教师策略", "Reference teacher") if encoder == "reference"
                    else tr("接触学生策略", "Contact student"))
            if dual:
                draw.rounded_rectangle((14, policy_y-11, 242, policy_y+11), 6, fill="#1e2b3d", outline="#559aff")
        row(policy_y, mode, "Tab" if dual else "")
        y = 439 if presets else 368
        self.goal_row = None
        if goal_mode and manual is not None:
            self.goal_row = y
            draw.rounded_rectangle((14, y-13, 242, y+13), 6, fill="#153837", outline=mint)
            title = {"mouse": tr("鼠标选点", "Click target"), "pad": tr("摇杆移动目标", "Move target"),
                     "recorded": tr("录制目标", "Recorded goal")}[goal_mode]
            row(y, title, "M", mint)
        elif manual is None:
            row(y, tr("仅参考动作", "Motion only"), "")
        else:
            row(y, tr("手动指令", "Manual input") if manual else tr("直行指令", "Cruise") if free else tr("录制指令", "Recorded input"), "M")
        line_y = 455 if presets else 394
        draw.line((16, line_y, 240, line_y), fill="#2a394b")
        if not presets:
            row(420, tr("接触显示", "Overlays"), "", muted)
        for i, (name, color, key) in enumerate(((tr("参考接触", "Reference"), "#ff9947", "1"),
                                               (tr("实际接触", "Measured"), "#54e9f2", "2"),
                                               (tr("下次接触", "Next contact"), "#e390ff", "3"),
                                               (tr("参考动作", "Reference body"), "#ffb455", "G"))):
            if free and i in (0, 3):
                continue
            if i == 2 and encoder == "planner":
                name = tr("预测接触", "Planned contact")
            y = 475 + i*27 if presets else 453 + i*32
            color = color if visible[i] else "#607185"
            if i == 1:
                draw.line((19, y, 31, y), fill=color, width=2)
                draw.line((25, y-6, 25, y+6), fill=color, width=2)
            else:
                draw.rectangle((20, y-5, 30, y+5), outline=color, width=2)
            row(y, name, key, white if visible[i] else muted, 44)
        draw.rounded_rectangle(self.SCAN_RECT, 7, fill="#153837" if scan else "#1e2b3d",
                               outline=mint if scan else "#42556b")
        title = tr("仿真高程图", "Sim height scan")
        status = tr("开", "On") if scan else tr("关", "Off")
        row(586, title, status + "   H ", mint if scan else white, 26)
        if self.prediction is False:
            draw.rounded_rectangle((16, 608, 240, 673), 7, fill="#182335", outline="#33465c")
            label(26, 625, tr("未来姿态预测 · 缺少权重", "Forecast unavailable"), 15, muted)
            label(26, 652, tr("需载入同轮次的完整 last.pt", "Needs matching last.pt"), 13, muted)
        for bits, rect in self.prediction_buttons:
            active = bool(prediction_mask & bits)
            color = {3: mint, 1: "#559aff", 2: "#ff638b"}[bits]
            fill = {3: "#153837", 1: "#183457", 2: "#442537"}[bits]
            draw.rounded_rectangle(rect, 7, fill=fill if active else "#1e2b3d",
                                   outline=color if active else "#42556b")
            l, t, r, b = rect
            y = (t + b) // 2
            if bits == 3:
                status = tr("开", "On") if active else tr("关", "Off")
                row(y, tr("未来姿态预测", "Future pose"), status + "   P ", mint if active else white, 26)
            else:
                draw.ellipse((l+10, y-4, l+18, y+4), fill=color if active else None, outline=color, width=2)
                label(l+26, y, f"+0.{bits} s", 15, color if active else muted)
                label(r-11, y, str(bits+3), 13, muted, "rm")
        dy = self.prediction_height
        if free and not presets:
            row(614+dy, tr("切换地形", "Cycle terrain"), "B")
        else:
            row(614+dy, tr("降低 / 升高台阶", "Change rise") if free else tr("上一段 / 下一段", "Prev / next clip"), "[   ]")
        row(638+dy, tr("重新播放", "Restart"), "R")
        rec = self.recorder
        if rec is not None:
            color = "#ff7778" if rec.active or rec.error else mint
            draw.rounded_rectangle(self.RECORD_RECT, 9, fill="#3b222e" if rec.active else "#1e2b3d",
                                   outline=color, width=2)
            if rec.active:
                draw.rounded_rectangle((31, 679+dy, 43, 691+dy), 2, fill=color)
                secs = rec.frames // rec.fps
                title = tr("停止录制", "Stop") + f"   {secs//60:02}:{secs%60:02}"
            else:
                draw.ellipse((31, 679+dy, 43, 691+dy), fill="#ff7778")
                title = tr("录制失败 · 重试", "Failed / retry") if rec.error else tr("录制视频", "Record video")
            label(55, 685+dy, title, 17, color)
            label(224, 685+dy, "F9", 15, color, "rm")
            label(18, 730+dy, f"MP4   /   {rec.fps} FPS   /   ~/Videos", 13, muted)
        return image

    def draw(self, width, height, player, flags, paused, slow, context):
        scale = min(width / 3 / self.WIDTH, height / self.HEIGHT, max(1., height / 850))
        self.width = max(1, round(scale * self.WIDTH))
        self.height = max(1, round(scale * self.HEIGHT))
        state = (player.box, tuple(map(bool, player.clips)), player.encoder, bool(player.reference_frames),
                 paused, slow, None if player.v5 and player.encoder == "reference" else flags["manual"],
                 tuple(flags[k] for k in ("ref", "real", "next", "ghost")),
                 getattr(player, "stair_info", None), tuple(getattr(player, "stair_choices", ())), getattr(player, "free", False),
                 player.name if player.box == 3 else None, getattr(player, "goal_mode", None), flags.get("scan", False),
                 getattr(player, "down_start", None), getattr(player, "prediction_mask", 0),
                 bool(getattr(player, "dagger", False)))
        rec = self.recorder
        status = (rec.active, rec.error, rec.frames // rec.fps) if rec is not None else None
        key = (self.width, self.height, state, status)
        if self.cache != key:
            img = self.paint(*state).resize((self.width, self.height), Image.Resampling.LANCZOS)
            self.pixels = np.asarray(img)[::-1].ravel()
            self.cache = key
        mj.mjr_rectangle(mj.MjrRect(0, 0, self.width, height), .063, .098, .145, 1.)
        rect = mj.MjrRect(0, height-self.height, self.width, self.height)
        mj.mjr_drawPixels(self.pixels, None, rect, context)

    def hit(self, window):
        """Return a control target, -1 for unused panel space, or None for the scene."""
        x, y = gl.get_cursor_pos(window)
        ww, wh = gl.get_window_size(window)
        fw, fh = gl.get_framebuffer_size(window)
        if min(ww, wh, fw, fh, self.width, self.height) <= 0:
            return None
        x, y = x * fw / ww, y * fh / wh
        if not 0 <= x < self.width:
            return None
        x, y = x * self.WIDTH / self.width, y * self.HEIGHT / self.height
        if self.policy_row is not None and 14 <= x <= 242 and abs(y-self.policy_row) <= 11:
            return "policy"
        if self.goal_row is not None and 14 <= x <= 242 and abs(y-self.goal_row) <= 13:
            return "goal"
        l, t, r, b = self.SCAN_RECT
        if l <= x <= r and t <= y <= b:
            return "scan"
        for bits, (l, t, r, b) in self.prediction_buttons:
            if l <= x <= r and t <= y <= b:
                return "prediction", bits
        l, t, r, b = self.RECORD_RECT
        if self.recorder is not None and l <= x <= r and t <= y <= b:
            return "record"
        for index, (l, t, r, b) in self.stair_buttons:
            if l <= x <= r and t <= y <= b:
                return "stair", index
        return next((i for i, (l, t, r, b) in self.BUTTONS if l <= x <= r and t <= y <= b), -1)
