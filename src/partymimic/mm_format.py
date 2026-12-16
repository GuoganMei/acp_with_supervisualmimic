"""NumPy-only codec shared by T3 NPZ writers, audit tools, and the training loader."""

import numpy as np

MM_VERSIONS = {"fp32": 1, "mixed": 2}
MM_POINTS = 12  # current, +1..+10 policy goals, +11 for the last central difference


def encode_future(future, pos, precision):
    """Encode normalized, world-frame xyz/wxyz/joints, leaving the current pose untouched."""
    if precision not in MM_VERSIONS:
        raise ValueError(f"Unknown MM precision: {precision}")
    if precision == "mixed":
        # Relative to the issue frame, never relative to the preceding forecast.
        future = future.copy()
        future[..., :3] -= pos[:, None, :]
        with np.errstate(over="raise", invalid="raise"):
            future = future.astype(np.float16)
    return dict(motion_format="motion_matching", mm_version=MM_VERSIONS[precision], mm_future=future)


def decode_future(data, pos):
    """Return absolute FP32 forecasts. v1 stores xyz, v2 stores world-axis displacements."""
    version = data["mm_version"].item()
    if version not in MM_VERSIONS.values():
        raise ValueError(f"Unsupported MM version {version}")
    raw = data["mm_future"]
    mixed = version == MM_VERSIONS["mixed"]
    if (raw.shape != (len(pos), MM_POINTS - 1, 34) or raw.dtype != (np.float16 if mixed else np.float32)
            or pos.shape != (len(pos), 3) or pos.dtype != np.float32):
        raise ValueError(f"Invalid mm_future shape or dtype for version {version}")
    future = raw.astype(np.float32, copy=False)
    quat = future[..., 3:7]
    norms = np.linalg.norm(quat, axis=-1, keepdims=True)
    if not np.isfinite(future).all() or not np.isfinite(pos).all() or np.any(np.abs(norms - 1) > 1e-3):
        raise ValueError("Nonfinite MM pose or invalid future quaternion")
    if mixed:
        future[..., :3] += pos[:, None, :]
        quat /= norms
    return future
