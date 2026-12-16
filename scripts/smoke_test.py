"""
Smoke test for the project (no dataset required).

It creates a tiny synthetic image/mask pair, builds both models, runs a single
forward pass, computes metrics, and runs the lane-geometry utilities.

Usage:
    python scripts/smoke_test.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from evaluation.metrics import compute_all_metrics  # noqa: E402
from lane_analysis.curvature import analyze_lane_mask  # noqa: E402
from lane_analysis.vehicle_offset import compute_vehicle_offset  # noqa: E402
from models.attention_unet import build_attention_unet  # noqa: E402
from models.unet import build_unet  # noqa: E402


def make_synthetic_mask(h=256, w=512):
    """Create a simple two-lane mask."""
    mask = np.zeros((h, w), dtype=np.uint8)
    for y in range(h // 3, h):
        # left lane
        x_left = int(w * 0.35 + (h - y) * 0.15)
        x_right = int(w * 0.65 - (h - y) * 0.15)
        for dx in range(-2, 3):
            xl = min(max(x_left + dx, 0), w - 1)
            xr = min(max(x_right + dx, 0), w - 1)
            mask[y, xl] = 255
            mask[y, xr] = 255
    return mask


def main():
    print("=== Smoke test ===")
    print(f"Image size: {config.IMG_WIDTH}x{config.IMG_HEIGHT}")

    # Synthetic data
    mask = make_synthetic_mask(config.IMG_HEIGHT, config.IMG_WIDTH)
    image = np.zeros((config.IMG_HEIGHT, config.IMG_WIDTH, 3), dtype=np.float32)
    image[..., 1] = 0.3  # dark greenish road
    image[mask > 0] = [1.0, 1.0, 1.0]  # white lanes

    # Build models
    unet = build_unet((config.IMG_HEIGHT, config.IMG_WIDTH, 3), base_filters=16)
    attn = build_attention_unet((config.IMG_HEIGHT, config.IMG_WIDTH, 3), base_filters=16)
    print(f"U-Net params: {unet.count_params():,}")
    print(f"Attention U-Net params: {attn.count_params():,}")

    # Forward pass
    pred_u = unet.predict(image[None, ...], verbose=0)[0].squeeze()
    pred_a = attn.predict(image[None, ...], verbose=0)[0].squeeze()
    print(f"U-Net output shape: {pred_u.shape}, range: [{pred_u.min():.3f}, {pred_u.max():.3f}]")
    print(f"Attn U-Net output shape: {pred_a.shape}, range: [{pred_a.min():.3f}, {pred_a.max():.3f}]")

    # Metrics (using synthetic mask as both gt and pred for sanity)
    metrics = compute_all_metrics(mask / 255.0, mask / 255.0)
    print(f"Self-check metrics (gt vs gt): dice={metrics['dice']:.3f}, iou={metrics['iou']:.3f}")

    # Geometry
    geom = analyze_lane_mask(mask)
    offset = compute_vehicle_offset(mask)
    print(f"Curvature (m): {geom.center_curvature_m}")
    print(f"Direction: {geom.direction}")
    print(f"Offset: {offset['offset_m']} m ({offset['offset_direction']})")

    print("\nSmoke test passed.")


if __name__ == "__main__":
    main()
