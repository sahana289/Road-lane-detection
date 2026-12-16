"""
Inference pipeline shared by the Flask app and CLI scripts.

Loads a trained segmentation model, runs prediction on an image/frame,
overlays the lane mask, and computes curvature/offset/direction.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import tensorflow as tf

import config
from lane_analysis.curvature import analyze_lane_mask, draw_lane_overlay
from lane_analysis.vehicle_offset import compute_vehicle_offset, format_offset_text
from training.losses import (
    bce_dice_loss,
    dice_coefficient,
    iou_coefficient,
    precision_metric,
    recall_metric,
)

_CUSTOM_OBJECTS = {
    "bce_dice_loss": bce_dice_loss,
    "dice_coefficient": dice_coefficient,
    "iou_coefficient": iou_coefficient,
    "precision_metric": precision_metric,
    "recall_metric": recall_metric,
}


class LanePipeline:
    def __init__(self, model_path: Optional[Path] = None, threshold: float = 0.5):
        self.model_path = Path(model_path) if model_path else None
        self.threshold = threshold
        self.model = None
        if self.model_path and self.model_path.exists():
            self.load_model(self.model_path)

    def load_model(self, model_path: Path):
        self.model_path = Path(model_path)
        self.model = tf.keras.models.load_model(str(self.model_path), custom_objects=_CUSTOM_OBJECTS)
        return self

    @property
    def is_ready(self) -> bool:
        return self.model is not None

    def _preprocess(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int]]:
        """Resize and normalize image for model input. Returns (input_tensor, original_size)."""
        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (config.IMG_WIDTH, config.IMG_HEIGHT), interpolation=cv2.INTER_LINEAR)
        x = resized.astype(np.float32) / 255.0
        return x[None, ...], (w, h)

    def predict_mask(self, image_bgr: np.ndarray) -> np.ndarray:
        """Return binary mask (H_model,W_model) as uint8 {0,255}."""
        if not self.is_ready:
            raise RuntimeError("No model loaded. Train a model or provide a valid model path.")
        x, _ = self._preprocess(image_bgr)
        pred = self.model.predict(x, verbose=0)[0].squeeze()  # (H,W) float
        mask = (pred > self.threshold).astype(np.uint8) * 255
        return mask

    def analyze_image(self, image_bgr: np.ndarray) -> Dict:
        """
        Run full pipeline on a BGR image.

        Returns a dict containing:
            overlay_bgr, mask, mask_resized_to_original, curvature_m, direction,
            offset_m, offset_direction, offset_text, confidence, lane_width_px
        """
        if not self.is_ready:
            raise RuntimeError("No model loaded. Train a model or provide a valid model path.")

        x, (orig_w, orig_h) = self._preprocess(image_bgr)
        pred = self.model.predict(x, verbose=0)[0].squeeze()  # (H,W)
        mask_small = (pred > self.threshold).astype(np.uint8) * 255

        # Geometry on model-resolution mask
        geom = analyze_lane_mask(mask_small, debug=False)
        offset = compute_vehicle_offset(mask_small)

        # Overlay at model resolution then resize back to original for display
        resized_bgr = cv2.resize(image_bgr, (config.IMG_WIDTH, config.IMG_HEIGHT), interpolation=cv2.INTER_LINEAR)
        overlay_small = draw_lane_overlay(resized_bgr, mask_small)
        overlay = cv2.resize(overlay_small, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        mask_orig = cv2.resize(mask_small, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

        return {
            "overlay_bgr": overlay,
            "mask": mask_small,
            "mask_original": mask_orig,
            "curvature_m": geom.center_curvature_m,
            "left_curvature_m": geom.left_curvature_m,
            "right_curvature_m": geom.right_curvature_m,
            "direction": geom.direction,
            "lane_width_px": geom.lane_width_px,
            "offset_m": offset["offset_m"],
            "offset_direction": offset["offset_direction"],
            "offset_text": format_offset_text(offset),
            "offset_confidence": offset["confidence"],
        }


def format_curvature_text(curvature_m: Optional[float]) -> str:
    if curvature_m is None:
        return "Curvature: N/A"
    if curvature_m > 5000:
        return "Curvature: ~straight"
    return f"Curvature radius: {curvature_m:.1f} m"
