"""
Evaluate a trained lane-segmentation model on a dataset split.

Produces:
- metrics JSON
- confusion matrix plot
- ROC curve plot
- prediction overlay plot
- error heatmap plot

Usage:
    python evaluation/evaluate.py --model outputs/checkpoints/unet_best.keras --split test --name unet
    python evaluation/evaluate.py --model outputs/checkpoints/attention_unet_best.keras --split test --name attention_unet
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from evaluation.metrics import compute_all_metrics  # noqa: E402
from evaluation.visualizations import (  # noqa: E402
    plot_confusion_matrix,
    plot_error_heatmap,
    plot_prediction_overlays,
    plot_roc_curve,
)
from training.data_loader import get_splits  # noqa: E402
from training.losses import (  # noqa: E402
    bce_dice_loss,
    dice_coefficient,
    iou_coefficient,
    precision_metric,
    recall_metric,
)


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a trained lane segmentation model.")
    p.add_argument("--model", type=Path, required=True, help="Path to saved .keras model.")
    p.add_argument("--split", choices=["train", "val", "test"], default="test")
    p.add_argument("--name", type=str, default=None, help="Name used in output files (defaults to model stem).")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--limit", type=int, default=0, help="Limit number of samples (0 = all).")
    p.add_argument("--save-predictions", action="store_true", help="Save individual predicted masks to outputs/predictions/<name>/")
    return p.parse_args()


def load_model(model_path: Path):
    return tf.keras.models.load_model(
        str(model_path),
        custom_objects={
            "bce_dice_loss": bce_dice_loss,
            "dice_coefficient": dice_coefficient,
            "iou_coefficient": iou_coefficient,
            "precision_metric": precision_metric,
            "recall_metric": recall_metric,
        },
    )


def read_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (config.IMG_WIDTH, config.IMG_HEIGHT), interpolation=cv2.INTER_LINEAR)
    img = img.astype(np.float32) / 255.0
    return img


def read_mask(path: Path) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Could not read mask: {path}")
    mask = cv2.resize(mask, (config.IMG_WIDTH, config.IMG_HEIGHT), interpolation=cv2.INTER_NEAREST)
    mask = (mask > 127).astype(np.float32)
    return mask[..., None]


def main():
    args = parse_args()
    model_path = args.model
    if not model_path.exists():
        print(f"[ERROR] Model not found: {model_path}")
        sys.exit(1)

    name = args.name or model_path.stem.replace("_best", "").replace("_last", "")
    print(f"=== Evaluating {name} on {args.split} split ===")

    train_pairs, val_pairs, test_pairs = get_splits()
    split_map = {"train": train_pairs, "val": val_pairs, "test": test_pairs}
    pairs = split_map[args.split]
    if args.limit and args.limit > 0:
        pairs = pairs[: args.limit]
    if not pairs:
        print(f"[ERROR] No samples found for split '{args.split}'. Run scripts/prepare_tusimple.py first.")
        sys.exit(1)

    print(f"Loading model: {model_path}")
    model = load_model(model_path)

    y_true_all = []
    y_pred_all = []
    images_sample = []
    masks_true_sample = []
    masks_pred_sample = []

    pred_dir = config.PREDICTIONS_DIR / name
    if args.save_predictions:
        pred_dir.mkdir(parents=True, exist_ok=True)

    # Aggregate confusion counts to avoid holding all pixels in memory twice
    total_tp = total_fp = total_tn = total_fn = 0

    # For ROC we collect a subsample of pixels
    roc_y_true = []
    roc_y_score = []
    rng = np.random.default_rng(42)
    max_roc_pixels = 2_000_000
    collected = 0

    for img_path, mask_path in tqdm(pairs, desc=f"Evaluating ({args.split})", unit="img"):
        img = read_image(img_path)
        gt = read_mask(mask_path)
        pred = model.predict(img[None, ...], verbose=0)[0]  # (H,W,1), float 0..1

        pred_bin = (pred > args.threshold).astype(np.uint8)
        gt_bin = (gt > 0.5).astype(np.uint8)

        tp = int(np.sum((gt_bin == 1) & (pred_bin == 1)))
        tn = int(np.sum((gt_bin == 0) & (pred_bin == 0)))
        fp = int(np.sum((gt_bin == 0) & (pred_bin == 1)))
        fn = int(np.sum((gt_bin == 1) & (pred_bin == 0)))
        total_tp += tp
        total_fp += fp
        total_tn += tn
        total_fn += fn

        # Collect ROC sample
        if collected < max_roc_pixels:
            flat_gt = gt_bin.ravel()
            flat_pred = pred.ravel().astype(np.float32)
            # sample pixels from this image
            n_take = min(flat_gt.size, max(1000, (max_roc_pixels - collected) // max(1, len(pairs))))
            if n_take >= flat_gt.size:
                idx = np.arange(flat_gt.size)
            else:
                idx = rng.choice(flat_gt.size, size=n_take, replace=False)
            roc_y_true.append(flat_gt[idx])
            roc_y_score.append(flat_pred[idx])
            collected += len(idx)

        # Keep a few samples for visualization
        if len(images_sample) < 8:
            images_sample.append(img)
            masks_true_sample.append(gt)
            masks_pred_sample.append(pred)

        if args.save_predictions:
            out_mask = (pred_bin.squeeze() * 255).astype(np.uint8)
            cv2.imwrite(str(pred_dir / img_path.name), out_mask)

    # Compute metrics from aggregated counts
    smooth = 1e-6
    dice = (2 * total_tp + smooth) / (2 * total_tp + total_fp + total_fn + smooth)
    iou = (total_tp + smooth) / (total_tp + total_fp + total_fn + smooth)
    precision = (total_tp + smooth) / (total_tp + total_fp + smooth)
    recall = (total_tp + smooth) / (total_tp + total_fn + smooth)
    accuracy = (total_tp + total_tn) / max(total_tp + total_tn + total_fp + total_fn, 1)

    metrics = {
        "model": name,
        "model_path": str(model_path),
        "split": args.split,
        "num_samples": len(pairs),
        "threshold": args.threshold,
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(dice),
        "pixel_accuracy": float(accuracy),
        "tp": int(total_tp),
        "fp": int(total_fp),
        "tn": int(total_tn),
        "fn": int(total_fn),
    }

    plots_dir = config.PLOTS_DIR
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Plots
    plot_confusion_matrix(total_tp, total_fp, total_tn, total_fn,
                          plots_dir / f"confusion_matrix_{name}.png",
                          title=f"Confusion Matrix - {name}")

    y_true_flat = np.concatenate(roc_y_true) if roc_y_true else np.array([])
    y_score_flat = np.concatenate(roc_y_score) if roc_y_score else np.array([])
    roc_auc = None
    if y_true_flat.size > 0 and len(np.unique(y_true_flat)) > 1:
        roc_auc = plot_roc_curve(y_true_flat, y_score_flat,
                                 plots_dir / f"roc_curve_{name}.png",
                                 title=f"ROC Curve - {name}")
        metrics["roc_auc"] = float(roc_auc)
    else:
        print("[WARN] Could not compute ROC curve (insufficient class variety in sample).")

    plot_prediction_overlays(images_sample, masks_true_sample, masks_pred_sample,
                             plots_dir / f"prediction_overlays_{name}.png",
                             title=f"Prediction Overlays - {name}", n=min(6, len(images_sample)))

    plot_error_heatmap(masks_true_sample, masks_pred_sample,
                       plots_dir / f"error_heatmap_{name}.png",
                       title=f"Error Heatmap - {name}", n=min(6, len(images_sample)))

    # Save metrics
    metrics_path = plots_dir / f"metrics_{name}.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== Results ===")
    for k in ["dice", "iou", "precision", "recall", "f1", "pixel_accuracy"]:
        print(f"  {k:>15}: {metrics[k]:.4f}")
    if roc_auc is not None:
        print(f"  {'roc_auc':>15}: {roc_auc:.4f}")
    print(f"\nSaved metrics: {metrics_path}")
    print(f"Saved plots to: {plots_dir}")


if __name__ == "__main__":
    main()
