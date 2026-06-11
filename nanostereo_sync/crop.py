"""Common visible region crop calculation after alignment."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class CropBox:
    x: int
    y: int
    width: int
    height: int


def compute_common_crop(
    width: int,
    height: int,
    right_shift_x: float = 0.0,
    right_shift_y: float = 0.0,
    right_rotate_deg: float = 0.0,
    crop_padding: int = 0,
) -> CropBox:
    """Compute a crop rectangle valid for both eyes after right-eye alignment.

    Alignment on the right eye uses pad+crop shift (same output dimensions) and
    optional rotation (black corners). This function estimates the largest
    inscribed axis-aligned rectangle that avoids rotation artifacts and shift
    edge loss on both streams.
    """
    w, h = int(width), int(height)
    if w < 32 or h < 32:
        raise ValueError(f"Frame too small for crop: {w}x{h}")

    pad_x = abs(int(round(right_shift_x)))
    pad_y = abs(int(round(right_shift_y)))

    margin_x = pad_x
    margin_y = pad_y

    if abs(right_rotate_deg) > 1e-6:
        theta = abs(right_rotate_deg) * math.pi / 180.0
        rot_margin = int(math.ceil(min(w, h) * math.sin(theta) * 0.5))
        margin_x = max(margin_x, rot_margin)
        margin_y = max(margin_y, rot_margin)

    margin_x += int(crop_padding)
    margin_y += int(crop_padding)

    max_margin_x = w // 4
    max_margin_y = h // 4
    margin_x = min(margin_x, max_margin_x)
    margin_y = min(margin_y, max_margin_y)

    crop_w = w - 2 * margin_x
    crop_h = h - 2 * margin_y
    if crop_w < 16 or crop_h < 16:
        return CropBox(0, 0, w, h)

    return CropBox(margin_x, margin_y, crop_w, crop_h)
