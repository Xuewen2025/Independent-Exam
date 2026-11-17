"""Navsim-free frame transforms shared by extraction, tagging and metrics."""

from __future__ import annotations

import numpy as np


def global_to_frame(xyh: np.ndarray, origin_xyh) -> np.ndarray:
    """Express global (x, y, heading) rows in the frame of pose `origin_xyh`."""
    ox, oy, oh = origin_xyh
    c, s = np.cos(oh), np.sin(oh)
    dx = xyh[:, 0] - ox
    dy = xyh[:, 1] - oy
    h = np.arctan2(np.sin(xyh[:, 2] - oh), np.cos(xyh[:, 2] - oh))
    return np.stack([c * dx + s * dy, -s * dx + c * dy, h], axis=-1)


def frame_to_global(local_xyh: np.ndarray, origin_xyh) -> np.ndarray:
    ox, oy, oh = origin_xyh
    c, s = np.cos(oh), np.sin(oh)
    x = ox + c * local_xyh[:, 0] - s * local_xyh[:, 1]
    y = oy + s * local_xyh[:, 0] + c * local_xyh[:, 1]
    return np.stack([x, y, local_xyh[:, 2] + oh], axis=-1)
