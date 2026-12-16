"""Record one MuJoCo viewport frame per simulation tick."""
from datetime import datetime
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image


class Recorder:
    def __init__(self, checkpoint, fps):
        self.directory = Path.home() / "Videos"
        self.name = checkpoint.stem if checkpoint else "reference"
        self.fps = fps
        self.active = False
        self.encoder = None
        self.frames = 0
        self.error = False

    def toggle(self, mode, terrain):
        if self.active:
            self.stop()
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.path = self.directory / f"{self.name}_{mode}_{terrain}_{stamp}.mp4"
        self.frames = 0
        self.error = False
        self.active = True
        print(f"Recording {self.path.resolve()}", flush=True)

    def start(self, size):
        from imageio_ffmpeg import get_ffmpeg_exe

        self.directory.mkdir(parents=True, exist_ok=True)
        self.size = size
        w, h = size
        self.encoder = subprocess.Popen([
            get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-n",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
            "-framerate", str(self.fps), "-i", "pipe:0", "-vf", "vflip",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.path),
        ], stdin=subprocess.PIPE)

    def capture(self, viewport, context):
        # Crop at most one pixel for H.264 4:2:0. Hold the initial output size.
        w, h = viewport.width & ~1, viewport.height & ~1
        if not w or not h:
            return
        try:
            if self.encoder is None:
                self.start((w, h))
            rgb = np.empty((h, w, 3), dtype=np.uint8)
            rect = mj.MjrRect(viewport.left, viewport.bottom, w, h)
            mj.mjr_readPixels(rgb, None, rect, context)
            if (w, h) != self.size:
                from PIL import ImageOps
                rgb = np.asarray(ImageOps.pad(Image.fromarray(rgb), self.size))
            self.encoder.stdin.write(rgb.tobytes())
            self.frames += 1
        except (OSError, ImportError, RuntimeError, ValueError) as exc:
            print(f"Recording failed: {exc}", flush=True)
            self.error = True
            self.stop()

    def stop(self):
        self.active = False
        encoder, self.encoder = self.encoder, None
        if encoder is None:
            return
        try:
            encoder.stdin.close()
        except OSError:
            self.error = True
        if encoder.wait() or self.error:
            self.error = True
            print(f"Could not finalize recording: {self.path}", flush=True)
        else:
            print(f"Saved {self.path.resolve()} ({self.frames / self.fps:.2f}s)", flush=True)
