"""World-frame MM tracking diagnostics. Geometry lives only in the render scene."""
from functools import lru_cache
from collections import deque
import math

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ACTUAL = (49, 210, 255)
TARGET = (255, 120, 24)
VECTOR = (255, 237, 94)
IDENTITY = np.eye(3).ravel()
ZERO = np.zeros(3)
RGBA = {color: np.array([*color, 255], np.float32)/255 for color in (ACTUAL, TARGET, VECTOR)}


@lru_cache
def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def add_geom(scene, kind, color, start, radius, end=None):
    geom = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(geom, kind, np.full(3, radius), start, IDENTITY, RGBA[color])
    if end is not None:
        mj.mjv_connector(geom, kind, radius, start, end)
    geom.emission = .25
    geom.specular = 0
    scene.ngeom += 1


class XYOverlay:
    def __init__(self, target_label="MM target"):
        self.target_label = target_label
        self.markers = True
        self.trails = True
        self.points = None
        self.path = []
        self.recent = deque(maxlen=150)
        self.stride = 4
        self.tick = 0

    def update(self, actual, target, reset=False, ground=0.):
        if reset:
            self.path.clear()
            self.recent.clear()
            self.tick, self.stride = 0, 4
        # Both trajectories are in world coordinates. Separate their render heights
        # slightly so overlapping segments do not flicker on the floor.
        self.points = np.array([[*actual, ground+.015], [*target, ground+.020]], dtype=float)
        self.recent.append(self.points)
        if self.tick % self.stride == 0:
            self.path.append(self.points)
            # Retain the start and the full time span even in long interactive runs.
            if len(self.path) > 512:
                self.path = self.path[::2]
                self.stride *= 2
        self.tick += 1

    def draw_scene(self, scene):
        if self.points is None:
            return
        if self.markers and scene.ngeom + 3 <= scene.maxgeom:
            a, b = self.points.copy()
            a[2] = b[2] = a[2]+.032
            length = np.linalg.norm(b-a)
            if length > 1e-6:
                add_geom(scene, mj.mjtGeom.mjGEOM_ARROW, VECTOR, a, min(.009, length*.09), b)
            add_geom(scene, mj.mjtGeom.mjGEOM_SPHERE, TARGET, b, .019)
            add_geom(scene, mj.mjtGeom.mjGEOM_SPHERE, ACTUAL, a, .012)
        if self.trails:
            previous = self.points
            for pair in reversed(self.path):
                if scene.ngeom+2 > scene.maxgeom:
                    break
                for i, color in enumerate((ACTUAL, TARGET)):
                    start, end = pair[i], previous[i]
                    if abs(start[0]-end[0])+abs(start[1]-end[1]) > 1e-6:
                        add_geom(scene, mj.mjtGeom.mjGEOM_CAPSULE, color, start, .004, end)
                previous = pair

    def panel(self):
        """Magnified top view. Positive X goes right and positive Y goes up, regardless of camera yaw."""
        a, b = self.points[:, :2]
        dx, dy = b-a
        distance = math.hypot(dx, dy)
        radius = .15 * 2**math.ceil(math.log2(max(1., distance/.15)))
        scale = 88/radius
        cx, cy = 148, 150
        image = Image.new("RGB", (296, 358), (14, 24, 38))
        draw = ImageDraw.Draw(image)
        white, muted = (241, 247, 255), (172, 192, 210)
        draw.text((14, 12), "WORLD XY", font=font(17), fill=white)
        draw.text((282, 12), f"{100*distance:.1f} cm", anchor="ra", font=font(17), fill=VECTOR)
        for r in (44, 88):
            draw.ellipse((cx-r, cy-r, cx+r, cy+r), outline=(54, 76, 99))
        draw.line((cx-110, cy, cx+110, cy), fill=(79, 98, 121))
        draw.line((cx, cy-100, cx, cy+100), fill=(79, 98, 121))
        if self.trails and len(self.recent) > 1:
            # Clip the magnified paths to the graph, keeping the text clear.
            graph = image.crop((cx-96, cy-96, cx+96, cy+96))
            pen = ImageDraw.Draw(graph)
            paths = (np.asarray(self.recent)[:, :, :2]-a)*[scale, -scale] + 96
            for line, color in zip(paths.transpose(1, 0, 2), ((29, 139, 177), (197, 93, 26))):
                pen.line([tuple(pt) for pt in line], fill=color, width=2)
            image.paste(graph, (cx-96, cy-96))
        draw.text((cx+5, 38), "+Y", font=font(13), fill=muted)
        draw.text((260, cy-9), "+X", font=font(13), fill=muted)
        draw.text((12, 236), f"r = {radius*100:g} cm", font=font(12), fill=muted)
        tx, ty = cx+dx*scale, cy-dy*scale
        pixels = distance*scale
        if pixels > 1:
            ux, uy = (tx-cx)/pixels, (ty-cy)/pixels
            h = min(11., pixels*.45)
            draw.line((cx, cy, tx, ty), fill=VECTOR, width=3)
            draw.polygon([(tx, ty), (tx-ux*h-uy*h*.52, ty-uy*h+ux*h*.52),
                          (tx-ux*h+uy*h*.52, ty-uy*h-ux*h*.52)], fill=VECTOR)
        draw.ellipse((cx-4, cy-4, cx+4, cy+4), fill=ACTUAL)
        draw.ellipse((tx-7, ty-7, tx+7, ty+7), outline=TARGET, width=3)
        for y, label, values, color, unit in (
            (264, "Actual", a, ACTUAL, "m"),
            (292, self.target_label, b, TARGET, "m"),
            (320, "Delta", (100*dx, 100*dy), VECTOR, "cm"),
        ):
            draw.text((14, y), label, font=font(15), fill=color)
            draw.text((282, y), f"({values[0]:+.3f}, {values[1]:+.3f}) {unit}", anchor="ra", font=font(14), fill=white)
        return image

    def draw_panel(self, viewport, context):
        if not self.markers or self.points is None:
            return
        image = self.panel()
        image.thumbnail((max(1, viewport.width//3), max(1, viewport.height-135)))
        w, h = image.size
        rect = mj.MjrRect(viewport.left+viewport.width-w-12, viewport.height-h-12, w, h)
        mj.mjr_drawPixels(np.asarray(image)[::-1].ravel(), None, rect, context)
