"""
Visualization helpers for evaluation and reporting.

Generates the plots requested by the internship spec:
- Confusion matrix
- ROC curve
- Prediction overlays
- Error heatmaps
- Training history curves (also plotted by training scripts)
- Model comparison bar charts
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import auc, roc_curve


def ensure_dir(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)


def plot_confusion_matrix(tp, fp, tn, fn, out_path: Path, title: str = "Confusion Matrix"):
    cm = np.array([[tn, fp], [fn, tp]])
    labels = np.array([["TN", "FP"], ["FN", "TP"]])
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=False, fmt="d", cmap="Blues", cbar=True, ax=ax,
                xticklabels=["Pred Background", "Pred Lane"],
                yticklabels=["True Background", "True Lane"])
    # Overlay counts + labels
    for i in range(2):
        for j in range(2):
            ax.text(j + 0.5, i + 0.5, f"{labels[i, j]}\n{cm[i, j]:,}",
                    ha="center", va="center", color="black", fontsize=11)
    ax.set_title(title)
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    fig.tight_layout()
    ensure_dir(out_path)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_roc_curve(y_true_flat, y_score_flat, out_path: Path, title: str = "ROC Curve"):
    """Plot ROC curve from flattened ground-truth and predicted scores."""
    # Subsample if very large to keep plotting fast
    n = len(y_true_flat)
    if n > 2_000_000:
        rng = np.random.default_rng(42)
        idx = rng.choice(n, size=2_000_000, replace=False)
        y_true_flat = y_true_flat[idx]
        y_score_flat = y_score_flat[idx]

    fpr, tpr, _ = roc_curve(y_true_flat.astype(np.uint8), y_score_flat.astype(np.float32))
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, label=f"ROC (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", label="Random")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    ensure_dir(out_path)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return float(roc_auc)


def plot_prediction_overlays(images, masks_true, masks_pred, out_path: Path, title: str = "Predictions", n: int = 6):
    """Show image, ground truth, prediction, and overlay."""
    n = min(n, len(images))
    fig, axes = plt.subplots(n, 4, figsize=(16, 3 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)
    col_titles = ["Input", "Ground Truth", "Prediction", "Overlay (G=GT, R=Pred)"]
    for j, ct in enumerate(col_titles):
        axes[0, j].set_title(ct)

    for i in range(n):
        img = np.clip(images[i], 0, 1)
        gt = (masks_true[i].squeeze() > 0.5).astype(np.float32)
        pred = (masks_pred[i].squeeze() > 0.5).astype(np.float32)

        # Overlay: green=GT, red=pred, yellow=overlap
        overlay = img.copy()
        overlay[..., 0] = np.clip(overlay[..., 0] + pred * 0.7, 0, 1)  # red
        overlay[..., 1] = np.clip(overlay[..., 1] + gt * 0.7, 0, 1)    # green

        axes[i, 0].imshow(img)
        axes[i, 1].imshow(gt, cmap="gray")
        axes[i, 2].imshow(pred, cmap="gray")
        axes[i, 3].imshow(overlay)
        for j in range(4):
            axes[i, j].axis("off")

    fig.suptitle(title)
    fig.tight_layout()
    ensure_dir(out_path)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_error_heatmap(masks_true, masks_pred, out_path: Path, title: str = "Error Heatmap", n: int = 6):
    """
    Show per-pixel error maps.
    Colors: black=correct, red=false positive, blue=false negative, magenta=TP (for reference shown as white-ish via overlay).
    We'll render: correct background dark, TP green, FP red, FN blue.
    """
    n = min(n, len(masks_true))
    fig, axes = plt.subplots(n, 3, figsize=(12, 3 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)
    axes[0, 0].set_title("Ground Truth")
    axes[0, 1].set_title("Prediction")
    axes[0, 2].set_title("Error Map (FP=red, FN=blue, TP=green)")

    for i in range(n):
        gt = (masks_true[i].squeeze() > 0.5).astype(np.uint8)
        pred = (masks_pred[i].squeeze() > 0.5).astype(np.uint8)

        tp = (gt == 1) & (pred == 1)
        fp = (gt == 0) & (pred == 1)
        fn = (gt == 1) & (pred == 0)

        err = np.zeros((*gt.shape, 3), dtype=np.float32)
        err[tp] = [0.0, 1.0, 0.0]   # green
        err[fp] = [1.0, 0.0, 0.0]   # red
        err[fn] = [0.0, 0.3, 1.0]   # blue

        axes[i, 0].imshow(gt, cmap="gray")
        axes[i, 1].imshow(pred, cmap="gray")
        axes[i, 2].imshow(err)
        for j in range(3):
            axes[i, j].axis("off")

    fig.suptitle(title)
    fig.tight_layout()
    ensure_dir(out_path)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_model_comparison(results: Dict[str, dict], out_path: Path, metric_keys: List[str] = None):
    """
    Bar chart comparing models across metrics.
    results: {model_name: {metric: value, ...}}
    """
    if metric_keys is None:
        metric_keys = ["dice", "iou", "precision", "recall", "f1", "pixel_accuracy"]

    model_names = list(results.keys())
    metrics = [m for m in metric_keys if all(m in results[name] for name in model_names)]
    if not metrics:
        return

    x = np.arange(len(metrics))
    width = 0.35 if len(model_names) <= 2 else 0.8 / len(model_names)

    fig, ax = plt.subplots(figsize=(max(8, len(metrics) * 1.5), 5))
    for i, name in enumerate(model_names):
        vals = [results[name].get(m, 0) for m in metrics]
        offset = (i - (len(model_names) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=name)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_ylabel("Score")
    ax.set_title("Model Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", " ").title() for m in metrics], rotation=20)
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    ensure_dir(out_path)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
