"""
Data loading utilities for lane segmentation training.

Reads image/mask pairs from `dataset/images` and `dataset/masks` (or from a
manifest CSV produced by the preparation script) and builds tf.data pipelines.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Tuple

import numpy as np
import tensorflow as tf

import config


def _resolve(path_str: str) -> Path:
    p = Path(path_str)
    if not p.is_absolute():
        p = config.PROJECT_ROOT / p
    return p


def load_manifest(manifest_path: Path) -> List[dict]:
    """Load a manifest CSV with columns: image,mask,split."""
    rows = []
    with open(manifest_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def discover_pairs(images_dir: Path, masks_dir: Path) -> List[Tuple[Path, Path]]:
    """Discover image/mask pairs by matching filenames."""
    image_paths = sorted(
        [p for p in images_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    )
    pairs = []
    for img_path in image_paths:
        mask_path = masks_dir / img_path.name
        if not mask_path.exists():
            # try .png mask for .jpg image
            mask_path = masks_dir / (img_path.stem + ".png")
        if mask_path.exists():
            pairs.append((img_path, mask_path))
    return pairs


def split_pairs(
    pairs: List[Tuple[Path, Path]],
    train_ratio: float = config.TRAIN_RATIO,
    val_ratio: float = config.VAL_RATIO,
    seed: int = config.SEED,
):
    """Deterministic split of pairs into train/val/test."""
    rng = np.random.default_rng(seed)
    indices = np.arange(len(pairs))
    rng.shuffle(indices)
    n = len(pairs)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :]
    to_list = lambda idxs: [pairs[i] for i in idxs]
    return to_list(train_idx), to_list(val_idx), to_list(test_idx)


def get_splits(
    manifest_path: Path | None = None,
    images_dir: Path = config.IMAGES_DIR,
    masks_dir: Path = config.MASKS_DIR,
):
    """
    Return (train_pairs, val_pairs, test_pairs) as lists of (image_path, mask_path).

    If a manifest CSV exists (with a 'split' column), it is used. Otherwise
    pairs are discovered from folders and split deterministically.
    """
    if manifest_path is None:
        manifest_path = config.DATASET_DIR / "manifest.csv"

    if manifest_path.exists():
        rows = load_manifest(manifest_path)
        # If manifest has split column, use it
        if rows and "split" in rows[0]:
            train, val, test = [], [], []
            for row in rows:
                img = _resolve(row["image"])
                mask = _resolve(row["mask"])
                split = row.get("split", "train").strip().lower()
                if not img.exists() or not mask.exists():
                    continue
                if split == "train":
                    train.append((img, mask))
                elif split in ("val", "valid", "validation"):
                    val.append((img, mask))
                elif split == "test":
                    test.append((img, mask))
                else:
                    train.append((img, mask))
            # Fallback: if only train exists, split it
            if train and not val and not test:
                return split_pairs(train)
            return train, val, test

    pairs = discover_pairs(images_dir, masks_dir)
    if not pairs:
        raise FileNotFoundError(
            f"No image/mask pairs found. Looked in {images_dir} and {masks_dir}. "
            "Run scripts/prepare_tusimple.py first."
        )
    return split_pairs(pairs)


# ---------------------------------------------------------------------------
# tf.data pipeline
# ---------------------------------------------------------------------------

def _read_image(path: tf.Tensor) -> tf.Tensor:
    img = tf.io.read_file(path)
    img = tf.image.decode_png(img, channels=3)
    img = tf.image.convert_image_dtype(img, tf.float32)  # [0,1]
    img = tf.image.resize(img, [config.IMG_HEIGHT, config.IMG_WIDTH])
    return img


def _read_mask(path: tf.Tensor) -> tf.Tensor:
    mask = tf.io.read_file(path)
    mask = tf.image.decode_png(mask, channels=1)
    mask = tf.image.resize(mask, [config.IMG_HEIGHT, config.IMG_WIDTH], method="nearest")
    mask = tf.cast(mask > 127, tf.float32)  # binary 0/1
    return mask


def _augment(image: tf.Tensor, mask: tf.Tensor):
    """Light augmentation for training only. Applied to image and mask consistently."""
    # Horizontal flip
    if tf.random.uniform(()) > 0.5:
        image = tf.image.flip_left_right(image)
        mask = tf.image.flip_left_right(mask)
    # Small brightness/contrast jitter (image only)
    image = tf.image.random_brightness(image, max_delta=0.1)
    image = tf.image.random_contrast(image, lower=0.9, upper=1.1)
    image = tf.clip_by_value(image, 0.0, 1.0)
    return image, mask


def make_dataset(
    pairs: List[Tuple[Path, Path]],
    batch_size: int = config.BATCH_SIZE,
    shuffle: bool = False,
    augment: bool = False,
    seed: int = config.SEED,
) -> tf.data.Dataset:
    """Build a tf.data.Dataset from (image_path, mask_path) pairs."""
    if not pairs:
        raise ValueError("Cannot build dataset from empty pair list.")

    image_paths = [str(p[0]) for p in pairs]
    mask_paths = [str(p[1]) for p in pairs]

    ds = tf.data.Dataset.from_tensor_slices((image_paths, mask_paths))

    def _load(img_path, mask_path):
        return _read_image(img_path), _read_mask(mask_path)

    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)

    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(pairs), 1000), seed=seed, reshuffle_each_iteration=True)
    if augment:
        ds = ds.map(lambda img, m: _augment(img, m), num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds
