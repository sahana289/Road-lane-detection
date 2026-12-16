"""
Compare U-Net and Attention U-Net evaluation results.

Reads metrics JSON files produced by evaluation/evaluate.py and generates a
comparison bar chart.

Usage:
    python evaluation/compare_models.py
    python evaluation/compare_models.py --metrics outputs/plots/metrics_unet.json outputs/plots/metrics_attention_unet.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from evaluation.visualizations import plot_model_comparison  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Compare lane segmentation model metrics.")
    p.add_argument("--metrics", nargs="*", type=Path, default=None,
                   help="Metrics JSON files to compare. Defaults to outputs/plots/metrics_*.json")
    p.add_argument("--out", type=Path, default=None, help="Output plot path.")
    return p.parse_args()


def main():
    args = parse_args()
    metrics_files = args.metrics
    if not metrics_files:
        metrics_files = sorted(config.PLOTS_DIR.glob("metrics_*.json"))

    if not metrics_files:
        print("[ERROR] No metrics JSON files found. Run evaluation/evaluate.py first.")
        sys.exit(1)

    results = {}
    for mf in metrics_files:
        if not mf.exists():
            print(f"[WARN] Skipping missing file: {mf}")
            continue
        with open(mf, "r", encoding="utf-8") as f:
            data = json.load(f)
        name = data.get("model") or mf.stem.replace("metrics_", "")
        results[name] = data

    if not results:
        print("[ERROR] No metrics loaded.")
        sys.exit(1)

    out_path = args.out or (config.PLOTS_DIR / "model_comparison.png")
    plot_model_comparison(results, out_path)

    # Print table
    metrics_keys = ["dice", "iou", "precision", "recall", "f1", "pixel_accuracy", "roc_auc"]
    names = list(results.keys())
    header = ["metric"] + names
    print("\n=== Model Comparison ===")
    print(f"{'Metric':<20}" + "".join(f"{n:>20}" for n in names))
    print("-" * (20 + 20 * len(names)))
    for k in metrics_keys:
        row = f"{k:<20}"
        for n in names:
            v = results[n].get(k)
            row += f"{v:>20.4f}" if isinstance(v, (int, float)) else f"{'N/A':>20}"
        print(row)

    # Save combined summary
    summary_path = config.PLOTS_DIR / "comparison_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved comparison plot: {out_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
