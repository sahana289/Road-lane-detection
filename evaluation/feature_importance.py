"""
Generate a real feature-importance chart for the trained lane segmentation model.

Method: occlusion sensitivity.
An image region is replaced with black pixels and the drop in mean predicted
lane probability over ground-truth lane pixels is measured. A larger drop means
that region is more important to the model.

Usage:
    .\\.venv\\Scripts\\python.exe evaluation\\feature_importance.py --model outputs/checkpoints/attention_unet_best.keras --name attention_unet --samples 20
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from evaluation.evaluate import load_model, read_image, read_mask  # noqa: E402
from training.data_loader import get_splits  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Generate occlusion-based feature importance chart.")
    p.add_argument("--model", type=Path, default=config.ATTENTION_UNET_MODEL_PATH)
    p.add_argument("--name", type=str, default="attention_unet")
    p.add_argument("--split", choices=["train", "val", "test"], default="test")
    p.add_argument("--samples", type=int, default=20)
    return p.parse_args()


def region_slices(h: int, w: int):
    return {
        "Top quarter": (slice(0, h // 4), slice(0, w)),
        "Upper road": (slice(h // 4, h // 2), slice(0, w)),
        "Center road": (slice(h // 2, 3 * h // 4), slice(0, w)),
        "Bottom road": (slice(3 * h // 4, h), slice(0, w)),
        "Left side": (slice(0, h), slice(0, w // 3)),
        "Center strip": (slice(0, h), slice(w // 3, 2 * w // 3)),
        "Right side": (slice(0, h), slice(2 * w // 3, w)),
    }


def occlude(img: np.ndarray, ys, xs) -> np.ndarray:
    out = img.copy()
    out[ys, xs, :] = 0.0
    return out


def lane_confidence(pred: np.ndarray, gt: np.ndarray) -> float:
    lane = gt[:, :, 0] > 0.5
    if not np.any(lane):
        return 0.0
    return float(pred[:, :, 0][lane].mean())


def main():
    args = parse_args()
    if not args.model.exists():
        print(f"[ERROR] Model not found: {args.model}")
        sys.exit(1)

    train_pairs, val_pairs, test_pairs = get_splits()
    split_map = {"train": train_pairs, "val": val_pairs, "test": test_pairs}
    pairs = split_map[args.split]
    if not pairs:
        print("[ERROR] No dataset pairs found.")
        sys.exit(1)

    n = min(args.samples, len(pairs))
    pairs = pairs[:n]
    print(f"Loading model: {args.model}")
    model = load_model(args.model)
    print(f"Computing occlusion sensitivity on {n} {args.split} samples...")

    h, w = config.IMG_HEIGHT, config.IMG_WIDTH
    regions = region_slices(h, w)
    region_names = list(regions.keys())
    all_drops = []

    for i, (img_path, mask_path) in enumerate(pairs, 1):
        img = read_image(img_path)
        gt = read_mask(mask_path)

        variants = [img]
        for ys, xs in regions.values():
            variants.append(occlude(img, ys, xs))

        batch = np.stack(variants, axis=0)
        preds = model.predict(batch, verbose=0)
        baseline_conf = lane_confidence(preds[0], gt)

        drops = []
        for pred in preds[1:]:
            conf = lane_confidence(pred, gt)
            drops.append(baseline_conf - conf)

        all_drops.append(drops)
        print(f"  {i}/{n} {img_path.name}: baseline lane confidence = {baseline_conf:.4f}")

    mean_raw = np.mean(np.array(all_drops), axis=0)
    importance = np.maximum(mean_raw, 0.0)
    order = np.argsort(importance)[::-1]
    sorted_names = [region_names[i] for i in order]
    sorted_values = importance[order]
    sorted_raw = mean_raw[order]

    plots_dir = config.PLOTS_DIR
    plots_dir.mkdir(parents=True, exist_ok=True)

    out_json = plots_dir / f"feature_importance_{args.name}.json"
    out_png = plots_dir / f"feature_importance_{args.name}.png"

    result = {
        "model": args.name,
        "method": "Occlusion sensitivity: mean drop in lane probability over GT lane pixels",
        "split": args.split,
        "samples": n,
        "regions": {
            name: {
                "importance": float(importance[i]),
                "raw_mean_drop": float(mean_raw[i]),
            }
            for i, name in enumerate(region_names)
        },
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        pass

    colors = ["#4C78A8" if v < np.max(sorted_values) * 0.7 else "#F58518" for v in sorted_values]
    fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=140)
    bars = ax.bar(sorted_names, sorted_values, color=colors, edgecolor="white", linewidth=0.8, zorder=3)

    for b, raw in zip(bars, sorted_raw):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + max(sorted_values.max() * 0.01, 1e-5),
            f"{b.get_height():.4f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax.set_title("Feature Importance / Input Region Importance", fontsize=14, fontweight="bold")
    ax.set_ylabel("Mean lane-confidence drop after occlusion")
    ax.set_xlabel("Image region")
    ax.set_xticklabels(sorted_names, rotation=20, ha="right")
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)

    print("\n=== Feature importance ===")
    for name in sorted_names:
        i = region_names.index(name)
        print(f"  {name:<14}: {importance[i]:.6f}")
    print(f"\nSaved chart: {out_png}")
    print(f"Saved JSON: {out_json}")


if __name__ == "__main__":
    main()
