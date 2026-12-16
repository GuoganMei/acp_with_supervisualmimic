"""Cached GLFW sidebar. Click targets use the same logical coordinates as the artwork."""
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
        self.elevation = False
        self.closed_loop = True
        self.actions = []
        self.cache = None
        self.width = 0
        path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
        self.zh = path.exists()
        self.fonts = {n: ImageFont.truetype(str(path) if self.zh else "DejaVuSans.ttf",
                                            n, index=2 if self.zh else 0) for n in (14, 16, 21)}

    def paint(self, paused, follow):
        image = Image.new("RGB", (300, 832), "#101925")
        draw = ImageDraw.Draw(image)
        self.actions.clear()

        def label(x, y, text, size=14, color="#a1b5ca", anchor="lm"):
            draw.text((x, y), text, font=self.fonts[size], fill=color, anchor=anchor)

        def tr(zh, en):
            return zh if self.zh else en

        def button(x, y, width, text, action, active=False):
            box = (x, y, x+width, y+38)
            draw.rounded_rectangle(box, 7, fill="#56dcc3" if active else "#253448")
            label(x+width/2, y+18, text, 16, "#082c32" if active else "#edf4ff", "mm")
            self.actions.append((box, action))

        label(18, 33, "T3  /  Motion Matching", 21, "#eff7ff")
        label(18, 75, tr("动作匹配", "Matching"))
        button(18, 94, 128, tr("普通", "Standard"), "ordinary", self.mode == "ordinary")
        button(154, 94, 128, tr("感知", "Perceptive") if self.available else "N/A", "perceptive", self.mode == "perceptive")
        label(18, 156, tr("摇杆输入", "Input") + "   /   F")
        button(18, 175, 128, tr("手动", "Manual"), "manual", not self.auto.enabled)
        button(154, 175, 128, tr("随机", "Random"), "random", self.auto.enabled and not self.auto.fast_reverse)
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
               self.auto.fast_reverse, paused, follow, self.reference, self.elevation, self.closed_loop,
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
        return next((a for (l,t,r,b), a in self.actions if l<=x<=r and t<=y<=b), "background")
