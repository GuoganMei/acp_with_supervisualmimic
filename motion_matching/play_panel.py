"""Cached GLFW sidebar. Click targets use the same logical coordinates as the artwork."""
from collections import deque
from pathlib import Path

import glfw as gl
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont


class Panel:
    def __init__(self, args, auto):
        self.mode, self.terrain = args.mm_mode, args.terrain
        self.spawn = list(args.spawn)
        self.auto = auto
        self.tracking = args.ckpt is not None
        self.reference = False
        self.reference_active = False
        self.elevation = False
        self.closed_loop = True
        self.actions = []
        self.cache = None
        self.width = 0
        self.depth = self.mode == "depth"
        self.show_velocity = self.mode == "velocity"
        self.show_points = self.depth and not getattr(args, "hide_points", False)
        self.show_depth = self.depth and not getattr(args, "hide_depth", False)
        self.group = getattr(args, "group", None)
        self.models = getattr(args, "depth_models", {})
        self.velocity_history = deque(maxlen=201)  # four seconds at 50 Hz, inclusive
        path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
        self.zh = path.exists()
        self.fonts = {n: ImageFont.truetype(str(path) if self.zh else "DejaVuSans.ttf",
                                            n, index=2 if self.zh else 0) for n in (14, 16, 21)}

    def draw_velocity(self, viewport, context, top=0):
        """Four seconds of local speeds, sampled on control ticks independently of render FPS."""
        width, height = 318, 267
        if not self.show_velocity or not self.velocity_history or viewport.width < 940 or viewport.height-top < 460:
            return
        image = Image.new("RGB", (width, height), "#101925")
        draw = ImageDraw.Draw(image)
        colors = ("#ffb455", "#56dcc3")
        font = self.fonts[14]
        draw.text((15, 18), "4 s    /    V", font=font, fill="#a1b5ca", anchor="lm")
        for j, name in enumerate(("指令", "实测") if self.zh else ("Command", "Actual")):
            draw.text((211+89*j, 18), name, font=font, fill=colors[j], anchor="rm")
        speeds = np.asarray(self.velocity_history)
        x = width-16 + np.arange(1-len(speeds), 1)*(width-32)/200
        for i, (name, scale) in enumerate((("vx    m/s", 2.), ("vy    m/s", 1.), ("wz    rad/s", 1.5))):
            y = 49+i*76
            draw.text((15, y), name, font=font, fill="#edf4ff", anchor="lm")
            draw.rectangle((15, y+16, width-15, y+57), fill="#172537")
            draw.line((15, y+36, width-15, y+36), fill="#3a4b60")
            for j, color in enumerate(colors):
                values = speeds[:, j, i]
                draw.text((211+89*j, y), f"{values[-1]:+.2f}", font=self.fonts[16], fill=color, anchor="rm")
                trace = y+36 - np.clip(values/scale, -1., 1.)*19
                draw.line(list(zip(x, trace)), fill=color, width=2)
        rect = mj.MjrRect(viewport.left+viewport.width-width-12, viewport.height-height-12-top, width, height)
        mj.mjr_drawPixels(np.asarray(image)[::-1].ravel(), None, rect, context)

    def paint(self, paused, follow):
        image = Image.new("RGB", (300, 832), "#101925")
        draw = ImageDraw.Draw(image)
        self.actions.clear()

        def label(x, y, text, size=14, color="#a1b5ca", anchor="lm"):
            draw.text((x, y), text, font=self.fonts[size], fill=color, anchor=anchor)

        def tr(zh, en):
            return zh if self.zh else en

        def button(x, y, width, text, action, active=False, *, size=16):
            box = (x, y, x+width, y+38)
            draw.rounded_rectangle(box, 7, fill="#56dcc3" if active else "#253448")
            label(x+width/2, y+18, text, size, "#082c32" if active else "#edf4ff", "mm")
            self.actions.append((box, action))

        velocity = self.mode == "velocity"
        if self.depth:
            label(18, 23, "T3  /  D435", 21, "#eff7ff")
            label(282, 23, tr("编码器  /  Tab", "Encoder  /  Tab"), 14, "#a1b5ca", "rm")
            button(18, 48, 128, tr("深度直控", "Depth"), "encoder_depth", not self.reference_active)
            button(154, 48, 128, tr("感知 MM 参考", "Perceptive MM"), "encoder_ref", self.reference_active, size=14)
            if self.models:
                choices = [("A", tr("A 原始", "A Orig")), ("B", "B F11"), ("C", tr("C 稠密", "C Dense"))]
                if "local" in self.models:
                    choices.insert(0, ("local", tr("本地", "Local")))
                stride = 270 // len(choices)
                for i, (key, name) in enumerate(choices):
                    action = key if key in self.models else "background"
                    button(18+stride*i, 94, stride-6, name if key in self.models else f"{key} —",
                           action, self.group == key, size=14 if len(choices) == 4 and not self.zh else 16)
            else:
                label(18, 110, tr("自选模型   /   手柄直控", "Custom model   /   Gamepad"))
        elif velocity:
            label(18, 33, "T3  /  " + tr("平地速度控制", "Velocity control"), 21, "#eff7ff")
            label(18, 76, tr("手柄直控   ·   27 关节   ·   50 Hz", "Direct control  /  27 DoF  /  50 Hz"), 16, "#56dcc3")
            label(18, 110, tr("本体状态历史  +  三轴速度指令", "Proprioception + velocity commands"))
        else:
            label(18, 33, "T3  /  Motion Matching", 21, "#eff7ff")
            label(18, 75, tr("动作匹配", "Matching"))
            button(18, 94, 128, tr("普通", "Standard"), "ordinary", self.mode == "ordinary")
            button(154, 94, 128, tr("感知", "Perceptive") if self.available else "N/A", "perceptive", self.mode == "perceptive")
        label(18, 156, tr("摇杆输入", "Input") + "   /   F")
        button(18, 175, 128, tr("手动", "Manual"), "manual", not self.auto.enabled)
        button(154, 175, 128, tr("演示", "Demo") if velocity or self.depth else tr("随机", "Random"), "random", self.auto.enabled and not self.auto.fast_reverse)
        if self.depth:
            label(18, 239, tr("地形   /   切换后自动重置", "Terrain   /   resets on change"))
            for i, (key, text) in enumerate((("flat", tr("平地", "Flat")), ("box58", tr("翻箱 58 cm", "Box 58 cm")), ("door", tr("推门", "Door")))):
                button(18+90*i, 258, 84, text, key, self.terrain == key, size=14)
            for i, key in enumerate(("up10", "up15", "up18")):
                text = tr("上行 ", "Up ") + key[2:] + " cm"
                button(18+90*i, 304, 84, text, key, self.terrain == key, size=14)
            label(18, 363, tr("演示速度  m/s", "Demo speed  m/s"))
            label(150, 363, f"{self.auto.speed:.2f}", 16, "#eff7ff", "mm")
            button(186, 345, 44, "−", "slower")
            button(238, 345, 44, "+", "faster")
        elif velocity:
            label(18, 243, tr("操作指南", "Controls"))
            for i, (key, help_text) in enumerate([
                    ("WASD  /  LS", tr("前后与侧移", "Move")),
                    ("Q E  /  RS", tr("左转与右转", "Turn")),
                    ("Shift  /  LT", tr("加速", "Speed up")),
                    ("Space  /  A", tr("锁定停止", "Lock stop")),
                    ("Enter  /  Start", tr("回中后恢复", "Resume at rest"))]):
                label(18, 271+27*i, key, 16, "#edf4ff")
                label(280, 271+27*i, help_text, 16, "#a1b5ca", "rm")
        else:
            label(18, 239, tr("地形   /   切换后自动重置", "Terrain   /   resets on change"))
            for i, (key, zh, en) in enumerate([
                ("flat", "平地", "Flat"), ("bridge", "上行 + 下行", "Up + down"),
                ("up10", "上行 10 cm", "Up 10 cm"), ("up15", "上行 15 cm", "Up 15 cm"),
                ("up18", "上行 18 cm", "Up 18 cm"), ("down15", "下行 15 cm", "Down 15 cm")]):
                button(18+136*(i%2), 258+46*(i//2), 128, tr(zh, en), key, self.terrain == key)
        label(18, 418, tr("重置位姿   /   高度自动贴地", "Spawn   /   auto ground height"))
        for i, (axis, value) in enumerate(zip(("X", "Y", tr("朝向", "Yaw")), self.spawn)):
            y = 439+46*i
            label(18, y+18, axis, 16)
            label(85, y+18, f"{value:+.1f} m" if i<2 else f"{value:+.0f}°", 16, "#ffffff")
            button(186, y, 44, "−", (i, -1))
            button(238, y, 44, "+", (i, 1))
        button(18, 589, 94, tr("默认", "Default"), "default")
        button(120, 589, 162, tr("应用并重置  R", "Apply reset  R"), "reset", True)
        button(18, 645, 128, tr("继续", "Resume") if paused else tr("暂停", "Pause"), "pause")
        button(154, 645, 128, tr("跟随视角", "Follow"), "follow", follow)
        if self.depth:
            button(18, 692, 128, tr("扫描点  G", "Points  G"), "points", self.show_points)
            button(154, 692, 128, tr("深度图  I", "Depth  I"), "depth_image", self.show_depth)
            button(18, 738, 264, tr("速度曲线  V", "Velocity plot  V"), "speed_plot", self.show_velocity)
        elif velocity:
            label(18, 715, tr("V  速度曲线   前向 / 左向 / 左转", "V   Plot   Forward / Left / Yaw"), 16, "#edf4ff")
            label(18, 750, tr("实测为过去 0.5 秒的局部速度均值", "Actual speed, last 0.5 s"))
        else:
            button(18, 692, 128, tr("参考动作", "Reference") if self.tracking else tr("仅参考", "Ref only"),
                   "reference", self.reference or not self.tracking)
            sensing = self.mode == "perceptive"
            button(154, 692, 128, tr("高程点", "Elevation") if sensing else tr("高程点 · 禁用", "Elevation N/A"),
                   "elevation", sensing and self.elevation)
            enabled = sensing and self.tracking
            button(18, 738, 264, tr("闭环反馈 · 切换后重置", "Feedback / resets on change")
                   if enabled else tr("闭环反馈 · 禁用", "Feedback N/A"), "feedback", enabled and self.closed_loop)
        rec = self.recorder
        if rec.active:
            seconds = rec.frames // rec.fps
            text = tr("停止录制", "Stop") + f"  {seconds//60:02}:{seconds%60:02}   F9"
        elif rec.error:
            text = tr("录制失败 · 重试", "Failed / retry") + "   F9"
        else:
            text = tr("录制视频", "Record") + f"   MP4 / {rec.fps} FPS   F9"
        button(18, 784, 264, text, "record", rec.active)
        return image

    def draw(self, width, height, paused, follow, context):
        self.width = max(1, min(width//3, 320, round(height*300/832)))
        key = (self.width, height, self.mode, self.terrain, tuple(self.spawn), self.auto.enabled,
               self.auto.fast_reverse, paused, follow, self.reference_active, self.reference, self.elevation, self.closed_loop,
               self.show_points, self.show_depth, self.show_velocity, self.group, getattr(self.auto, "speed", None),
               self.recorder.active, self.recorder.error, self.recorder.frames // self.recorder.fps)
        if key != self.cache:
            img = self.paint(paused, follow).resize((self.width, height), Image.Resampling.LANCZOS)
            self.pixels = np.asarray(img)[::-1].ravel()
            self.cache = key
        mj.mjr_drawPixels(self.pixels, None, mj.MjrRect(0, 0, self.width, height), context)

    def hit(self, window):
        x, y = gl.get_cursor_pos(window)
        w, h = gl.get_window_size(window)
        x *= gl.get_framebuffer_size(window)[0]/max(1, w)
        if x >= self.width:
            return None
        x, y = x*300/self.width, y*832/max(1, h)
        return next((a for (left, top, right, bottom), a in self.actions
                     if left <= x <= right and top <= y <= bottom), "background")
