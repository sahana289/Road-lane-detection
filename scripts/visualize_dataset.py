"""
Visualize TuSimple samples: original image, generated mask, and overlay.

Useful to verify that JSON -> mask conversion is correct before training.

Usage:
    python scripts/visualize_dataset.py --num 6
    python scripts/visualize_dataset.py --manifest dataset/manifest.csv --num 10
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from training.data_loader import get_splits  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Visualize prepared dataset samples.")
    p.add_argument("--num", type=int, default=6, help="Number of samples to show.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=config.PLOTS_DIR / "dataset_samples.png")
    p.add_argument("--split", choices=["train", "val", "test", "all"], default="train")
    return p.parse_args()


def main():
    args = parse_args()
    train_pairs, val_pairs, test_pairs = get_splits()
    if args.split == "train":
        pairs = train_pairs
    elif args.split == "val":
        pairs = val_pairs
    elif args.split == "test":
        pairs = test_pairs
    else:
        pairs = train_pairs + val_pairs + test_pairs

    if not pairs:
        print("No prepared samples found. Run scripts/prepare_tusimple.py first.")
        sys.exit(1)

    rng = random.Random(args.seed)
    sample = pairs if len(pairs) <= args.num else rng.sample(pairs, args.num)
    n = len(sample)

    fig, axes = plt.subplots(n, 3, figsize=(12, 3 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)
    axes[0, 0].set_title("Image")
    axes[0, 1].set_title("Mask")
    axes[0, 2].set_title("Overlay")

    for i, (img_path, mask_path) in enumerate(sample):
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        overlay = img.copy()
        m = mask > 127
        overlay[m, 0] = 255
        overlay[m, 1] = np.clip(overlay[m, 1] * 0.3, 0, 255).astype(np.uint8)
        overlay[m, 2] = np.clip(overlay[m, 2] * 0.3, 0, 255).astype(np.uint8)

        axes[i, 0].imshow(img)
        axes[i, 1].imshow(mask, cmap="gray")
        axes[i, 2].imshow(overlay)
        for j in range(3):
            axes[i, j].axis("off")
        axes[i, 0].set_ylabel(img_path.name, fontsize=7)

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    plt.close(fig)
    print(f"Saved visualization: {args.out}")


if __name__ == "__main__":
    main()
