"""
Prepare TuSimple lane dataset for segmentation training.

What this script does:
1. Reads TuSimple label JSON files (each line is a JSON object).
2. Converts lane polyline points (x at sampled h_samples) into a binary mask.
3. Resizes images and masks to the configured training size.
4. Saves prepared images/masks and a manifest.csv.

Important TuSimple details handled here:
- Lane x coordinates with value -2 mean the lane is not present at that h_sample.
- Masks are resized with NEAREST interpolation to preserve binary labels.
- Original image size is 1280x720.

Usage:
    python scripts/prepare_tusimple.py --labels dataset/labels --clips dataset/clips --out dataset
    python scripts/prepare_tusimple.py --limit 100   # quick smoke test
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

# Allow running as `python scripts/prepare_tusimple.py` from project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare TuSimple dataset for lane segmentation.")
    parser.add_argument("--labels", type=Path, default=config.LABELS_DIR, help="Directory containing TuSimple label JSON files.")
    parser.add_argument("--clips", type=Path, default=config.CLIPS_DIR, help="Directory containing TuSimple clips/images.")
    parser.add_argument("--out", type=Path, default=config.DATASET_DIR, help="Output dataset directory.")
    parser.add_argument("--height", type=int, default=config.IMG_HEIGHT, help="Output image height.")
    parser.add_argument("--width", type=int, default=config.IMG_WIDTH, help="Output image width.")
    parser.add_argument("--thickness", type=int, default=config.LANE_THICKNESS, help="Lane line thickness (in original image pixels).")
    parser.add_argument("--limit", type=int, default=0, help="Process at most N samples total (0 = all).")
    parser.add_argument("--seed", type=int, default=config.SEED, help="Random seed for split.")
    parser.add_argument("--val-ratio", type=float, default=config.VAL_RATIO, help="Validation ratio (from train-labeled files).")
    parser.add_argument("--test-ratio", type=float, default=config.TEST_RATIO, help="Test ratio (from train-labeled files).")
    return parser.parse_args()


def read_label_file(label_path: Path):
    """
    Read a TuSimple label JSON file.
    Each line is a JSON object with keys: lanes, h_samples, raw_file, ...
    """
    records = []
    with open(label_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"[WARN] Skipping invalid JSON in {label_path}:{line_no}: {e}")
                continue
            records.append(obj)
    return records


def resolve_image_path(clips_dir: Path, labels_dir: Path, raw_file: str) -> Path | None:
    """
    Resolve the image path referenced by TuSimple's raw_file field.

    TuSimple raw_file examples:
      'clips/0313-1/06000/00000.jpg'
      'clips/0313-1/06000/00000.png'

    We try a few sensible locations.
    """
    raw = Path(raw_file)
    candidates = [
        clips_dir / raw,                          # clips_dir/clips/...
        clips_dir / Path(*raw.parts[1:]) if len(raw.parts) > 1 else clips_dir / raw,  # clips_dir/0313-1/...
        labels_dir.parent / raw,                  # dataset/clips/...
        labels_dir / raw,
        config.DATASET_DIR / raw,
    ]
    # Also try replacing backslashes and ensuring extension
    for cand in candidates:
        if cand.exists():
            return cand
    # Try glob by basename under clips_dir as a last resort
    matches = list(clips_dir.rglob(raw.name))
    if matches:
        # Prefer the one whose parent structure matches
        for m in matches:
            if raw.stem in str(m):
                return m
        return matches[0]
    return None


def make_lane_mask(record: dict, img_h: int, img_w: int, thickness: int) -> np.ndarray:
    """
    Convert TuSimple lane polylines to a binary mask.

    record['lanes'] is a list of lanes; each lane is a list of x coordinates
    corresponding to record['h_samples'] (y coordinates). x == -2 means missing.
    """
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    h_samples = record.get("h_samples", [])
    lanes = record.get("lanes", [])

    for lane_xs in lanes:
        points = []
        for x, y in zip(lane_xs, h_samples):
            if x is None or y is None:
                continue
            # TuSimple uses -2 for missing points
            if int(x) == -2:
                continue
            points.append((int(x), int(y)))

        if len(points) < 2:
            continue

        # Draw polyline segments
        for i in range(len(points) - 1):
            pt1 = points[i]
            pt2 = points[i + 1]
            cv2.line(mask, pt1, pt2, color=255, thickness=thickness)

    return mask


def split_records(records: list, val_ratio: float, test_ratio: float, seed: int):
    """Deterministic split into train/val/test."""
    rng = random.Random(seed)
    indices = list(range(len(records)))
    rng.shuffle(indices)
    n = len(indices)
    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)
    test_idx = set(indices[:n_test])
    val_idx = set(indices[n_test:n_test + n_val])
    splits = {}
    for i, rec in enumerate(records):
        if i in test_idx:
            splits[id(rec)] = "test"
        elif i in val_idx:
            splits[id(rec)] = "val"
        else:
            splits[id(rec)] = "train"
    return splits


def main():
    args = parse_args()
    labels_dir = args.labels
    clips_dir = args.clips
    out_dir = args.out
    images_out = out_dir / "images"
    masks_out = out_dir / "masks"
    images_out.mkdir(parents=True, exist_ok=True)
    masks_out.mkdir(parents=True, exist_ok=True)

    label_files = sorted(labels_dir.glob("*.json"))
    if not label_files:
        print(f"[ERROR] No label JSON files found in {labels_dir}")
        print("Expected TuSimple label files like label_data_0313.json / label_data_0531.json / label_data_0601.json")
        sys.exit(1)

    print(f"Found {len(label_files)} label file(s):")
    for lf in label_files:
        print(f"  - {lf.name}")

    # Read all records
    all_records = []
    for lf in label_files:
        recs = read_label_file(lf)
        for r in recs:
            r["_source_label_file"] = lf.name
        all_records.extend(recs)
        print(f"  {lf.name}: {len(recs)} records")

    if not all_records:
        print("[ERROR] No records loaded from label files.")
        sys.exit(1)

    # If using the official test split label file only, mark as test
    has_train_labels = any("label_data" in r.get("_source_label_file", "") for r in all_records)
    has_test_labels = any("test" in r.get("_source_label_file", "").lower() for r in all_records)

    # Build splits. If we have labeled training files, split them into train/val/test.
    # (TuSimple official test_label.json may not contain lane labels in the same way;
    #  if it does, we can still process it as test.)
    split_map = split_records(all_records, args.val_ratio, args.test_ratio, args.seed)

    # Override split for records coming from a file explicitly named like test_label.json
    # when train labels are also present (common case: use train labels for train/val/test).
    for r in all_records:
        src = r.get("_source_label_file", "").lower()
        if has_train_labels and src.startswith("test"):
            split_map[id(r)] = "test"

    if args.limit and args.limit > 0:
        all_records = all_records[: args.limit]
        print(f"[INFO] Limiting to first {len(all_records)} records (--limit).")

    manifest_rows = []
    skipped = 0
    processed = 0

    for rec in tqdm(all_records, desc="Preparing TuSimple", unit="img"):
        raw_file = rec.get("raw_file")
        if not raw_file:
            skipped += 1
            continue

        img_path = resolve_image_path(clips_dir, labels_dir, raw_file)
        if img_path is None:
            skipped += 1
            if skipped <= 10:
                print(f"[WARN] Could not resolve image for raw_file={raw_file}")
            continue

        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            skipped += 1
            if skipped <= 10:
                print(f"[WARN] Failed to read image: {img_path}")
            continue

        img_h, img_w = img.shape[:2]
        mask = make_lane_mask(rec, img_h, img_w, thickness=args.thickness)

        # Resize: image with bilinear, mask with NEAREST (important!)
        img_resized = cv2.resize(img, (args.width, args.height), interpolation=cv2.INTER_LINEAR)
        mask_resized = cv2.resize(mask, (args.width, args.height), interpolation=cv2.INTER_NEAREST)

        # Build a stable filename
        # Use source + clip id + frame name to avoid collisions
        raw_parts = Path(raw_file).parts
        # e.g. ('clips','0313-1','06000','00000.jpg') -> 0313-1_06000_00000
        meaningful = [p for p in raw_parts if p.lower() not in {"clips"}]
        stem = "_".join(Path(p).stem for p in meaningful)
        stem = stem.replace(" ", "_")
        out_name = f"{stem}.png"

        out_img_path = images_out / out_name
        out_mask_path = masks_out / out_name

        # Avoid accidental overwrite by adding suffix if needed
        if out_img_path.exists():
            i = 1
            while True:
                candidate = f"{stem}_{i}.png"
                if not (images_out / candidate).exists():
                    out_name = candidate
                    out_img_path = images_out / out_name
                    out_mask_path = masks_out / out_name
                    break
                i += 1

        cv2.imwrite(str(out_img_path), img_resized)
        cv2.imwrite(str(out_mask_path), mask_resized)

        rel_img = out_img_path.relative_to(out_dir.parent)
        rel_mask = out_mask_path.relative_to(out_dir.parent)
        split = split_map.get(id(rec), "train")

        manifest_rows.append({
            "image": str(rel_img).replace("\\", "/"),
            "mask": str(rel_mask).replace("\\", "/"),
            "split": split,
            "source": rec.get("_source_label_file", ""),
            "raw_file": raw_file,
        })
        processed += 1

    # Write manifest
    manifest_path = out_dir / "manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "mask", "split", "source", "raw_file"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    # Summary
    n_train = sum(1 for r in manifest_rows if r["split"] == "train")
    n_val = sum(1 for r in manifest_rows if r["split"] == "val")
    n_test = sum(1 for r in manifest_rows if r["split"] == "test")

    print("\nDone.")
    print(f"  Processed: {processed}")
    print(f"  Skipped:   {skipped}")
    print(f"  Train/Val/Test: {n_train}/{n_val}/{n_test}")
    print(f"  Images:    {images_out}")
    print(f"  Masks:     {masks_out}")
    print(f"  Manifest:  {manifest_path}")
    print("\nNext step: train the model, e.g.")
    print("  python training/train_unet.py --epochs 30")


if __name__ == "__main__":
    main()
