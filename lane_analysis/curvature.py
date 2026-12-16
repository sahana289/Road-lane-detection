"""
Lane geometry analysis: extract lane pixels, fit polynomials, compute curvature.

This module works on a binary lane mask (H,W) produced by the segmentation model.
It estimates:
- left/right lane pixel positions (via sliding windows)
- polynomial fit in pixel space and in "meter" space
- curvature radius (meters)
- lane direction (left / right / straight)

Important note:
Real-world curvature/offset requires camera calibration and a perspective
transform. This project uses a common pinhole/pixel-to-meter approximation
(config.YM_PER_PIX, config.XM_PER_PIX) for demonstration. Document this
assumption in the report.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

import config


@dataclass
class LaneGeometry:
    left_fit: Optional[np.ndarray]
    right_fit: Optional[np.ndarray]
    left_curvature_m: Optional[float]
    right_curvature_m: Optional[float]
    center_curvature_m: Optional[float]
    direction: str
    lane_width_px: Optional[float]
    debug_image: Optional[np.ndarray]  # BGR visualization


def _find_lane_pixels_sliding_window(
    binary_warped: np.ndarray,
    nwindows: int = 9,
    margin: int = 50,
    minpix: int = 50,
):
    """
    Classic sliding-window lane pixel search.
    Returns left/right x,y pixel indices and an output visualization image.
    """
    histogram = np.sum(binary_warped[binary_warped.shape[0] // 2 :, :], axis=0)
    out_img = np.dstack((binary_warped, binary_warped, binary_warped)) * 255

    midpoint = histogram.shape[0] // 2
    leftx_base = int(np.argmax(histogram[:midpoint]))
    rightx_base = int(np.argmax(histogram[midpoint:]) + midpoint)

    # If histogram is empty (no pixels), fall back to quarter positions
    if histogram[:midpoint].max() == 0:
        leftx_base = midpoint // 2
    if histogram[midpoint:].max() == 0:
        rightx_base = midpoint + midpoint // 2

    window_height = int(binary_warped.shape[0] // nwindows)
    nonzero = binary_warped.nonzero()
    nonzeroy = np.array(nonzero[0])
    nonzerox = np.array(nonzero[1])

    leftx_current = leftx_base
    rightx_current = rightx_base

    left_lane_inds = []
    right_lane_inds = []

    for window in range(nwindows):
        win_y_low = binary_warped.shape[0] - (window + 1) * window_height
        win_y_high = binary_warped.shape[0] - window * window_height
        win_xleft_low = leftx_current - margin
        win_xleft_high = leftx_current + margin
        win_xright_low = rightx_current - margin
        win_xright_high = rightx_current + margin

        # Draw windows (for debug)
        cv2.rectangle(out_img, (win_xleft_low, win_y_low), (win_xleft_high, win_y_high), (0, 255, 0), 2)
        cv2.rectangle(out_img, (win_xright_low, win_y_low), (win_xright_high, win_y_high), (0, 255, 0), 2)

        good_left_inds = (
            (nonzeroy >= win_y_low)
            & (nonzeroy < win_y_high)
            & (nonzerox >= win_xleft_low)
            & (nonzerox < win_xleft_high)
        ).nonzero()[0]
        good_right_inds = (
            (nonzeroy >= win_y_low)
            & (nonzeroy < win_y_high)
            & (nonzerox >= win_xright_low)
            & (nonzerox < win_xright_high)
        ).nonzero()[0]

        left_lane_inds.append(good_left_inds)
        right_lane_inds.append(good_right_inds)

        if len(good_left_inds) > minpix:
            leftx_current = int(np.mean(nonzerox[good_left_inds]))
        if len(good_right_inds) > minpix:
            rightx_current = int(np.mean(nonzerox[good_right_inds]))

    left_lane_inds = np.concatenate(left_lane_inds) if left_lane_inds else np.array([])
    right_lane_inds = np.concatenate(right_lane_inds) if right_lane_inds else np.array([])

    leftx = nonzerox[left_lane_inds] if len(left_lane_inds) else np.array([])
    lefty = nonzeroy[left_lane_inds] if len(left_lane_inds) else np.array([])
    rightx = nonzerox[right_lane_inds] if len(right_lane_inds) else np.array([])
    righty = nonzeroy[right_lane_inds] if len(right_lane_inds) else np.array([])

    return leftx, lefty, rightx, righty, out_img


def _fit_poly(y, x):
    """Fit a 2nd-order polynomial x = f(y). Returns coefficients or None."""
    if len(x) < 20 or len(y) < 20:
        return None
    try:
        return np.polyfit(y, x, 2)
    except (np.linalg.LinAlgError, TypeError, ValueError):
        return None


def _measure_curvature_m(fit, y_eval_px: float, ym_per_pix: float, xm_per_pix: float) -> Optional[float]:
    """
    Compute radius of curvature (meters) for polynomial x = A*y^2 + B*y + C
    evaluated at y_eval_px (in pixel coordinates).

    Convert coefficients to meter space:
      x_m = m_x * x_px, y_m = m_y * y_px
      x_px = A*y_px^2 + B*y_px + C
      => x_m = m_x*A*(y_m/m_y)^2 + m_x*B*(y_m/m_y) + m_x*C
    """
    if fit is None:
        return None
    A, B, _ = fit
    y_eval_m = y_eval_px * ym_per_pix
    A_m = A * (xm_per_pix / (ym_per_pix ** 2))
    B_m = B * (xm_per_pix / ym_per_pix)
    denom = abs(2 * A_m)
    if denom < 1e-9:
        return None
    curvature = ((1 + (2 * A_m * y_eval_m + B_m) ** 2) ** 1.5) / denom
    # Clamp absurd values (straight road -> very large radius)
    return float(min(curvature, 10000.0))


def _direction_from_fit(left_fit, right_fit, h: int) -> str:
    """
    Estimate road direction from lane polynomial derivative near image bottom.
    Uses average of available lane fits.
    """
    y_eval = h - 1
    slopes = []
    for fit in (left_fit, right_fit):
        if fit is None:
            continue
        A, B, _ = fit
        dx_dy = 2 * A * y_eval + B  # derivative of x(y)
        slopes.append(dx_dy)
    if not slopes:
        return "unknown"
    avg = float(np.mean(slopes))
    # In image coordinates, increasing x goes to the right.
    # A positive dx/dy near bottom means the lane goes rightward as y increases (downward).
    # For driving direction we interpret the curve: positive -> curves right, negative -> curves left.
    if avg > 0.5:
        return "right"
    if avg < -0.5:
        return "left"
    return "straight"


def analyze_lane_mask(
    mask: np.ndarray,
    ym_per_pix: float = config.YM_PER_PIX,
    xm_per_pix: float = config.XM_PER_PIX,
    debug: bool = False,
) -> LaneGeometry:
    """
    Analyze a binary lane mask and return curvature/direction information.

    Args:
        mask: binary mask (H,W) or (H,W,1), values 0/1 or 0/255.
        ym_per_pix: meters per pixel (vertical).
        xm_per_pix: meters per pixel (horizontal).
        debug: if True, include a debug visualization image.
    """
    if mask.ndim == 3:
        mask = mask.squeeze(-1)
    # Ensure binary uint8
    binary = (mask > 0.5).astype(np.uint8)
    if binary.max() == 0:
        # try 0-255 scale
        binary = (mask > 127).astype(np.uint8)

    h, w = binary.shape
    y_eval = min(config.CURVE_Y_EVAL, h - 1)

    leftx, lefty, rightx, righty, out_img = _find_lane_pixels_sliding_window(binary)

    left_fit = _fit_poly(lefty, leftx)
    right_fit = _fit_poly(righty, rightx)

    # Fallback: if only one lane is visible, we can still report a rough direction/curvature
    left_curv = _measure_curvature_m(left_fit, y_eval, ym_per_pix, xm_per_pix)
    right_curv = _measure_curvature_m(right_fit, y_eval, ym_per_pix, xm_per_pix)

    curvs = [c for c in [left_curv, right_curv] if c is not None]
    center_curv = float(np.mean(curvs)) if curvs else None

    direction = _direction_from_fit(left_fit, right_fit, h)

    lane_width_px = None
    if left_fit is not None and right_fit is not None:
        left_x = np.polyval(left_fit, y_eval)
        right_x = np.polyval(right_fit, y_eval)
        lane_width_px = float(abs(right_x - left_x))

    debug_img = None
    if debug:
        debug_img = out_img
        # Color lane pixels
        debug_img[lefty, leftx] = [255, 0, 0]    # blue-ish in BGR
        debug_img[righty, rightx] = [0, 0, 255]  # red

        # Draw fitted polynomials
        ploty = np.linspace(0, h - 1, h)
        for fit, color in [(left_fit, (255, 255, 0)), (right_fit, (255, 255, 0))]:
            if fit is None:
                continue
            fitx = np.polyval(fit, ploty)
            pts = np.array([np.stack([fitx, ploty], axis=1)], dtype=np.int32)
            cv2.polylines(debug_img, pts, isClosed=False, color=color, thickness=2)

    return LaneGeometry(
        left_fit=left_fit,
        right_fit=right_fit,
        left_curvature_m=left_curv,
        right_curvature_m=right_curv,
        center_curvature_m=center_curv,
        direction=direction,
        lane_width_px=lane_width_px,
        debug_image=debug_img,
    )


def draw_lane_overlay(image_bgr: np.ndarray, mask: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    """
    Overlay a green lane mask on a BGR image.
    image_bgr: HxWx3 uint8
    mask: HxW or HxWx1, binary or 0-255
    """
    out = image_bgr.copy()
    if mask.ndim == 3:
        mask = mask.squeeze(-1)
    mask_bin = (mask > 0.5).astype(np.uint8)
    if mask_bin.max() == 0:
        mask_bin = (mask > 127).astype(np.uint8)

    color = np.zeros_like(out)
    color[:, :, 1] = 255  # green in BGR
    m = mask_bin.astype(bool)
    out[m] = cv2.addWeighted(out[m], 1 - alpha, color[m], alpha, 0)
    return out
