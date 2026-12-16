"""
Train the baseline U-Net model for road lane segmentation.

Usage:
    python training/train_unet.py --epochs 30 --batch-size 8
    python training/train_unet.py --epochs 2 --limit 100   # quick smoke test
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

# Allow running as `python training/train_unet.py` from project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from models.unet import build_unet  # noqa: E402
from training.data_loader import get_splits, make_dataset  # noqa: E402
from training.losses import (  # noqa: E402
    bce_dice_loss,
    dice_coefficient,
    iou_coefficient,
    precision_metric,
    recall_metric,
)


def parse_args():
    p = argparse.ArgumentParser(description="Train U-Net for lane segmentation.")
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    p.add_argument("--base-filters", type=int, default=32)
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--limit", type=int, default=0, help="Limit number of samples per split (for quick tests).")
    p.add_argument("--no-augment", action="store_true", help="Disable training augmentation.")
    p.add_argument("--name", type=str, default="unet", help="Run name used for outputs.")
    return p.parse_args()


def set_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def plot_history(history: dict, out_path: Path, title: str):
    """Plot training curves (loss, dice, iou)."""
    import matplotlib.pyplot as plt

    metrics = [
        ("loss", "Loss"),
        ("dice_coefficient", "Dice Coefficient"),
        ("iou_coefficient", "IoU"),
    ]
    fig, axes = plt.subplots(1, len(metrics), figsize=(15, 4))
    for ax, (key, label) in zip(axes, metrics):
        if key in history:
            ax.plot(history[key], label=f"Train {label}")
        val_key = f"val_{key}"
        if val_key in history:
            ax.plot(history[val_key], label=f"Val {label}")
        ax.set_title(label)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.legend()
        ax.grid(True, alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    set_seeds(args.seed)

    print("=== U-Net Training ===")
    print(f"TensorFlow: {tf.__version__}")
    print(f"GPUs: {tf.config.list_physical_devices('GPU')}")

    # Data
    train_pairs, val_pairs, test_pairs = get_splits()
    if args.limit and args.limit > 0:
        train_pairs = train_pairs[: args.limit]
        val_pairs = val_pairs[: max(1, args.limit // 5)]
        test_pairs = test_pairs[: max(1, args.limit // 5)]

    print(f"Samples - train: {len(train_pairs)}, val: {len(val_pairs)}, test: {len(test_pairs)}")
    if not train_pairs:
        print("[ERROR] No training samples found. Run scripts/prepare_tusimple.py first.")
        sys.exit(1)
    if not val_pairs:
        # Fall back to a small split from train for smoke tests
        val_pairs = train_pairs[: max(1, len(train_pairs) // 10)]
        print(f"[WARN] No validation split found. Using {len(val_pairs)} samples from train as val.")

    train_ds = make_dataset(train_pairs, batch_size=args.batch_size, shuffle=True, augment=not args.no_augment, seed=args.seed)
    val_ds = make_dataset(val_pairs, batch_size=args.batch_size, shuffle=False, augment=False, seed=args.seed)

    # Model
    model = build_unet(
        input_shape=(config.IMG_HEIGHT, config.IMG_WIDTH, config.IMG_CHANNELS),
        base_filters=args.base_filters,
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss=bce_dice_loss,
        metrics=[dice_coefficient, iou_coefficient, precision_metric, recall_metric],
    )
    model.summary()

    # Output paths
    run_name = args.name
    ckpt_path = config.CHECKPOINTS_DIR / f"{run_name}_best.keras"
    last_path = config.CHECKPOINTS_DIR / f"{run_name}_last.keras"
    history_path = config.CHECKPOINTS_DIR / f"{run_name}_history.json"
    plot_path = config.PLOTS_DIR / f"{run_name}_training_curves.png"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    plot_path.parent.mkdir(parents=True, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(ckpt_path), monitor="val_dice_coefficient", mode="max",
            save_best_only=True, verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_dice_coefficient", mode="max",
            patience=8, restore_best_weights=True, verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(str(config.CHECKPOINTS_DIR / f"{run_name}_training_log.csv")),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    # Save final model and history
    model.save(str(last_path))
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump({k: [float(v) for v in vals] for k, vals in history.history.items()}, f, indent=2)

    plot_history(history.history, plot_path, title="U-Net Training Curves")

    # Quick eval on val
    print("\nEvaluating best weights on validation set...")
    best = tf.keras.models.load_model(
        str(ckpt_path),
        custom_objects={
            "bce_dice_loss": bce_dice_loss,
            "dice_coefficient": dice_coefficient,
            "iou_coefficient": iou_coefficient,
            "precision_metric": precision_metric,
            "recall_metric": recall_metric,
        },
    )
    val_metrics = best.evaluate(val_ds, verbose=1, return_dict=True)
    print("Validation metrics:", val_metrics)

    metrics_out = config.CHECKPOINTS_DIR / f"{run_name}_val_metrics.json"
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump({k: float(v) for k, v in val_metrics.items()}, f, indent=2)

    print(f"\nSaved best model: {ckpt_path}")
    print(f"Saved last model: {last_path}")
    print(f"Saved training curves: {plot_path}")
    print(f"Saved val metrics: {metrics_out}")


if __name__ == "__main__":
    main()
