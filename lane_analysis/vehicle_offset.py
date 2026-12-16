"""
Vehicle offset estimation from a lane segmentation mask.

The offset is the lateral distance between the vehicle center (assumed to be
the image center / camera center) and the lane center.

Assumptions (document these in the report):
- Camera is mounted at the vehicle center and points forward.
- The lane center at the bottom of the image is approximated as the midpoint
  between the detected left and right lane positions.
- Pixel-to-meter conversion uses config.XM_PER_PIX (approximate).

If only one lane is detected, the function returns None for offset because a
reliable lane center cannot be determined.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

import config
from lane_analysis.curvature import analyze_lane_mask


def compute_vehicle_offset(
    mask: np.ndarray,
    xm_per_pix: float = config.XM_PER_PIX,
    ym_per_pix: float = config.YM_PER_PIX,
) -> dict:
    """
    Compute vehicle lateral offset from lane center.

    Returns dict with:
        offset_m: signed offset in meters (positive = vehicle right of center)
        offset_direction: 'left' | 'right' | 'center' | 'unknown'
        lane_center_px: x coordinate of lane center (pixels) or None
        vehicle_center_px: x coordinate of vehicle/image center (pixels)
        confidence: 'high' | 'low' | 'none'
    """
    geom = analyze_lane_mask(mask, ym_per_pix=ym_per_pix, xm_per_pix=xm_per_pix, debug=False)

    if mask.ndim == 3:
        mask = mask.squeeze(-1)
    h, w = mask.shape[:2]
    y_eval = min(config.CURVE_Y_EVAL, h - 1)
    vehicle_center_px = w / 2.0

    result = {
        "offset_m": None,
        "offset_direction": "unknown",
        "lane_center_px": None,
        "vehicle_center_px": float(vehicle_center_px),
        "confidence": "none",
        "lane_width_px": geom.lane_width_px,
    }

    if geom.left_fit is None or geom.right_fit is None:
        # Can't compute reliable center with only one lane
        return result

    left_x = float(np.polyval(geom.left_fit, y_eval))
    right_x = float(np.polyval(geom.right_fit, y_eval))
    lane_center_px = (left_x + right_x) / 2.0

    offset_px = vehicle_center_px - lane_center_px  # + => vehicle is right of lane center
    offset_m = offset_px * xm_per_pix

    # Direction: if vehicle is right of center, it needs to move left
    if abs(offset_m) < 0.05:
        direction = "center"
    elif offset_m > 0:
        direction = "right"   # vehicle is to the right of lane center
    else:
        direction = "left"    # vehicle is to the left of lane center

    result.update({
        "offset_m": float(offset_m),
        "offset_direction": direction,
        "lane_center_px": float(lane_center_px),
        "confidence": "high",
    })
    return result


def format_offset_text(offset_result: dict) -> str:
    """Human-friendly offset description."""
    off = offset_result.get("offset_m")
    if off is None:
        return "Offset: N/A (lane center not detected)"
    direction = offset_result.get("offset_direction", "unknown")
    if direction == "center":
        return f"Offset: {abs(off):.2f} m (centered)"
    side = "right" if off > 0 else "left"
    return f"Offset: {abs(off):.2f} m {side} of center"
