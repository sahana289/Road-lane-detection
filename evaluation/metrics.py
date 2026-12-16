"""
Evaluation metrics for binary lane segmentation.

These functions operate on numpy arrays (binary masks) and are used by
evaluation scripts and the web app. Training-time Keras metrics are in
training/losses.py.
"""
from __future__ import annotations

import numpy as np


def _flatten_binary(y_true, y_pred, threshold: float = 0.5):
    y_true = (np.asarray(y_true).astype(np.float32) > 0.5).astype(np.uint8).ravel()
    y_pred = (np.asarray(y_pred).astype(np.float32) > threshold).astype(np.uint8).ravel()
    return y_true, y_pred


def confusion_counts(y_true, y_pred, threshold: float = 0.5):
    """Return TP, FP, TN, FN for binary segmentation."""
    yt, yp = _flatten_binary(y_true, y_pred, threshold)
    tp = int(np.sum((yt == 1) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    return tp, fp, tn, fn


def dice_score(y_true, y_pred, threshold: float = 0.5, smooth: float = 1e-6) -> float:
    tp, fp, tn, fn = confusion_counts(y_true, y_pred, threshold)
    return float((2 * tp + smooth) / (2 * tp + fp + fn + smooth))


def iou_score(y_true, y_pred, threshold: float = 0.5, smooth: float = 1e-6) -> float:
    tp, fp, tn, fn = confusion_counts(y_true, y_pred, threshold)
    return float((tp + smooth) / (tp + fp + fn + smooth))


def precision_score(y_true, y_pred, threshold: float = 0.5, smooth: float = 1e-6) -> float:
    tp, fp, tn, fn = confusion_counts(y_true, y_pred, threshold)
    return float((tp + smooth) / (tp + fp + smooth))


def recall_score(y_true, y_pred, threshold: float = 0.5, smooth: float = 1e-6) -> float:
    tp, fp, tn, fn = confusion_counts(y_true, y_pred, threshold)
    return float((tp + smooth) / (tp + fn + smooth))


def f1_score(y_true, y_pred, threshold: float = 0.5, smooth: float = 1e-6) -> float:
    # For binary segmentation, F1 is the same formula as Dice.
    return dice_score(y_true, y_pred, threshold, smooth)


def pixel_accuracy(y_true, y_pred, threshold: float = 0.5) -> float:
    tp, fp, tn, fn = confusion_counts(y_true, y_pred, threshold)
    total = tp + tn + fp + fn
    return float((tp + tn) / total) if total > 0 else 0.0


def compute_all_metrics(y_true, y_pred, threshold: float = 0.5) -> dict:
    tp, fp, tn, fn = confusion_counts(y_true, y_pred, threshold)
    smooth = 1e-6
    dice = (2 * tp + smooth) / (2 * tp + fp + fn + smooth)
    iou = (tp + smooth) / (tp + fp + fn + smooth)
    precision = (tp + smooth) / (tp + fp + smooth)
    recall = (tp + smooth) / (tp + fn + smooth)
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(dice),  # same as dice for binary case
        "pixel_accuracy": float(accuracy),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "threshold": float(threshold),
    }
