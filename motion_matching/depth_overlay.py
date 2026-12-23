"""Play overlays for the delayed, optical-Z image consumed by the T3 controller."""

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

# More colour resolution in the range from the toe to the first few risers.
METRES = (0.25, 0.70, 1.0, 1.4, 2.0, 4.0)
COLORS = np.array(
    [
        [255, 241, 189],
        [255, 178, 85],
        [78, 231, 197],
        [36, 162, 207],
        [76, 80, 163],
        [28, 31, 63],
    ]
)


def colorize(z):
    return np.stack([np.interp(z, METRES, c) for c in COLORS.T], axis=-1).astype(
        np.uint8
    )


def draw_points(policy):
    # Draw the complete cloud with the depth buffer still active. Dense images have
    # more hits than the MuJoCo scene's geom slots. The offset is for display only.
    from OpenGL import GL

    xyz, z = policy.scan_points()
    if not len(z):
        return
    rgbxyz = np.empty((len(z), 6), np.float32)
    rgbxyz[:, :3] = colorize(z) / 255.0
    rgbxyz[:, 3:] = xyz
    rgbxyz[:, 5] += 0.004
    GL.glPushAttrib(GL.GL_ALL_ATTRIB_BITS)
    GL.glPushClientAttrib(GL.GL_CLIENT_VERTEX_ARRAY_BIT)
    try:
        GL.glDisable(GL.GL_LIGHTING)
        GL.glDisable(GL.GL_TEXTURE_2D)
        GL.glDisable(GL.GL_FOG)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glPointSize(2.0 if policy.image.shape[-1] > 32 else 3.0)
        GL.glInterleavedArrays(GL.GL_C3F_V3F, 0, rgbxyz)
        GL.glDrawArrays(GL.GL_POINTS, 0, len(z))
    finally:
        GL.glPopClientAttrib()
        GL.glPopAttrib()


def draw_image(viewport, context, policy, font):
    """Nearest-neighbour enlargement. Return used height to place the speed chart below it."""
    z = policy.image[0].numpy()
    scale = max(
        1,
        min(
            288 // z.shape[1],
            (viewport.width - 54) // z.shape[1],
            (viewport.height - 92) // z.shape[0],
        ),
    )
    w, h = z.shape[1] * scale, z.shape[0] * scale
    width, height = w + 30, h + 76
    if width + 24 > viewport.width or height + 24 > viewport.height:
        return 0
    panel = Image.new("RGB", (width, height), "#101925")
    draw = ImageDraw.Draw(panel)
    label = f"D435   /   {z.shape[1]} x {z.shape[0]}" if w >= 192 else "D435"
    draw.text((15, 18), label, font=font, fill="#eff7ff", anchor="lm")
    if w >= 210:
        draw.text(
            (width - 15, 18), "20 ms    /    I", font=font, fill="#a1b5ca", anchor="rm"
        )
    panel.paste(
        Image.fromarray(colorize(z)).resize((w, h), Image.Resampling.NEAREST), (15, 35)
    )
    # Logarithmic legend, using the exact same colour function as the cloud.
    ramp = np.geomspace(METRES[0], METRES[-1], w)
    panel.paste(Image.fromarray(colorize(np.tile(ramp, (6, 1)))), (15, h + 43))
    for d, x, anchor in [
        (0.25, 15, "lm"),
        (1.0, width / 2, "mm"),
        (4.0, width - 15, "rm"),
    ]:
        if w >= 160 or (w >= 96 and d != 1.0):
            draw.text(
                (x, height - 15), f"{d:g} m", font=font, fill="#ccddeb", anchor=anchor
            )
    rect = mj.MjrRect(
        viewport.left + viewport.width - width - 12,
        viewport.height - height - 12,
        width,
        height,
    )
    mj.mjr_drawPixels(np.asarray(panel)[::-1].ravel(), None, rect, context)
    return height + 10
