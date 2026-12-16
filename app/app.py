"""
Flask web application for AI-DL-044 Road Lane Detection.

Features:
- Upload a single image -> lane overlay + curvature/offset/direction
- Upload multiple images (batch) -> process each and show results
- Upload a video -> process frames with smoothing, return downloadable video

Run:
    python app/app.py
Then open http://127.0.0.1:5000
"""
from __future__ import annotations

import json
import os
import sys
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, flash, redirect, render_template, request, send_file, url_for
from werkzeug.utils import secure_filename

# Allow running as `python app/app.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from app.pipeline import LanePipeline, format_curvature_text  # noqa: E402

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "ai-dl-044-lane-detection-dev")
app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH_MB * 1024 * 1024

# Ensure folders exist
config.UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
config.RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)

# Load model at startup (best available). Can be overridden via env var.
def _resolve_default_model() -> Path | None:
    env = os.environ.get("LANE_MODEL_PATH")
    if env:
        p = Path(env)
        return p if p.exists() else None
    # Prefer attention model if present, else unet
    for candidate in [config.ATTENTION_UNET_MODEL_PATH, config.UNET_MODEL_PATH]:
        if candidate.exists():
            return candidate
    # Fallback: any *_best.keras
    best = sorted(config.CHECKPOINTS_DIR.glob("*_best.keras"))
    return best[0] if best else None


DEFAULT_MODEL_PATH = _resolve_default_model()
pipeline = LanePipeline(model_path=DEFAULT_MODEL_PATH, threshold=0.5)


def allowed_file(filename: str, allowed: set) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed


def _unique_name(filename: str) -> str:
    name = secure_filename(filename)
    stem, ext = os.path.splitext(name)
    return f"{stem}_{uuid.uuid4().hex[:8]}{ext}"


def _save_result_image(image_bgr: np.ndarray, prefix: str = "result") -> str:
    name = f"{prefix}_{uuid.uuid4().hex[:10]}.png"
    out_path = config.RESULTS_FOLDER / name
    cv2.imwrite(str(out_path), image_bgr)
    return name


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    model_name = pipeline.model_path.name if pipeline.model_path else "No model loaded"
    return render_template("index.html", model_name=model_name, model_ready=pipeline.is_ready)


def _load_metrics_summary():
    summaries = []
    for path in sorted(config.PLOTS_DIR.glob("metrics_*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        summaries.append({
            "name": data.get("model", path.stem.replace("metrics_", "")),
            "split": data.get("split", "-"),
            "num_samples": data.get("num_samples", "-"),
            "dice": data.get("dice"),
            "iou": data.get("iou"),
            "precision": data.get("precision"),
            "recall": data.get("recall"),
            "f1": data.get("f1"),
            "pixel_accuracy": data.get("pixel_accuracy"),
            "roc_auc": data.get("roc_auc"),
        })
    return summaries


def _available_plots():
    wanted = [
        ("Model Comparison", "model_comparison.png", "Side-by-side comparison of model metrics."),
        ("U-Net Training Curves", "unet_training_curves.png", "Training/validation curves for U-Net."),
        ("Attention U-Net Training Curves", "attention_unet_training_curves.png", "Training/validation curves for Attention U-Net."),
        ("U-Net Confusion Matrix", "confusion_matrix_unet.png", "Pixel-level confusion matrix for U-Net."),
        ("Attention U-Net Confusion Matrix", "confusion_matrix_attention_unet.png", "Pixel-level confusion matrix for Attention U-Net."),
        ("U-Net ROC Curve", "roc_curve_unet.png", "ROC curve for U-Net predictions."),
        ("Attention U-Net ROC Curve", "roc_curve_attention_unet.png", "ROC curve for Attention U-Net predictions."),
        ("U-Net Prediction Overlays", "prediction_overlays_unet.png", "Sample prediction overlays (U-Net)."),
        ("Attention U-Net Prediction Overlays", "prediction_overlays_attention_unet.png", "Sample prediction overlays (Attention U-Net)."),
        ("U-Net Error Heatmap", "error_heatmap_unet.png", "FP/FN error visualization (U-Net)."),
        ("Attention U-Net Error Heatmap", "error_heatmap_attention_unet.png", "FP/FN error visualization (Attention U-Net)."),
        ("Dataset Samples", "dataset_samples.png", "Prepared dataset image/mask/overlay samples."),
    ]
    plots = []
    for title, filename, caption in wanted:
        path = config.PLOTS_DIR / filename
        if path.exists():
            plots.append({"title": title, "filename": filename, "caption": caption})
    # Include any other PNG plots not in the list
    known = {p["filename"] for p in plots}
    for path in sorted(config.PLOTS_DIR.glob("*.png")):
        if path.name in known:
            continue
        plots.append({
            "title": path.stem.replace("_", " ").title(),
            "filename": path.name,
            "caption": "Generated plot.",
        })
    return plots


@app.route("/metrics")
def metrics_page():
    return render_template(
        "metrics.html",
        model_name=pipeline.model_path.name if pipeline.model_path else "No model loaded",
        model_ready=pipeline.is_ready,
        metrics=_load_metrics_summary(),
        plots=_available_plots(),
    )


@app.route("/plots/<path:filename>")
def serve_plot(filename: str):
    safe = secure_filename(Path(filename).name)
    path = config.PLOTS_DIR / safe
    if not path.exists() or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
        return ("Not found", 404)
    return send_file(str(path))


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/predict", methods=["POST"])
def predict_image():
    if not pipeline.is_ready:
        flash("No trained model is loaded. Train a model first (see README).", "error")
        return redirect(url_for("index"))

    if "image" not in request.files:
        flash("No image file uploaded.", "error")
        return redirect(url_for("index"))

    file = request.files["image"]
    if file.filename == "":
        flash("No file selected.", "error")
        return redirect(url_for("index"))

    if not allowed_file(file.filename, config.ALLOWED_IMAGE_EXTENSIONS):
        flash("Unsupported image format. Allowed: png, jpg, jpeg, bmp.", "error")
        return redirect(url_for("index"))

    filename = _unique_name(file.filename)
    upload_path = config.UPLOAD_FOLDER / filename
    file.save(str(upload_path))

    image = cv2.imread(str(upload_path), cv2.IMREAD_COLOR)
    if image is None:
        flash("Could not read the uploaded image.", "error")
        return redirect(url_for("index"))

    try:
        result = pipeline.analyze_image(image)
    except Exception as e:
        flash(f"Inference failed: {e}", "error")
        return redirect(url_for("index"))

    # Save outputs
    overlay_name = _save_result_image(result["overlay_bgr"], prefix="overlay")
    mask_name = _save_result_image(cv2.cvtColor(result["mask_original"], cv2.COLOR_GRAY2BGR), prefix="mask")

    # Also save original as png for consistent display
    original_name = _save_result_image(image, prefix="original")

    # Save downloadable JSON report
    report = {
        "model": pipeline.model_path.name if pipeline.model_path else "N/A",
        "source_file": file.filename,
        "curvature_m": result["curvature_m"],
        "curvature_text": format_curvature_text(result["curvature_m"]),
        "direction": result["direction"],
        "offset_m": result["offset_m"],
        "offset_direction": result["offset_direction"],
        "offset_text": result["offset_text"],
        "offset_confidence": result["offset_confidence"],
        "lane_width_px": result["lane_width_px"],
        "original_image": original_name,
        "overlay_image": overlay_name,
        "mask_image": mask_name,
    }
    report_name = f"report_{uuid.uuid4().hex[:10]}.json"
    report_path = config.RESULTS_FOLDER / report_name
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    context = {
        "original_image": original_name,
        "overlay_image": overlay_name,
        "mask_image": mask_name,
        "curvature_text": format_curvature_text(result["curvature_m"]),
        "curvature_m": result["curvature_m"],
        "direction": result["direction"],
        "offset_text": result["offset_text"],
        "offset_m": result["offset_m"],
        "offset_direction": result["offset_direction"],
        "offset_confidence": result["offset_confidence"],
        "model_name": pipeline.model_path.name if pipeline.model_path else "N/A",
        "report_file": report_name,
    }
    return render_template("result.html", **context)


@app.route("/batch", methods=["GET", "POST"])
def batch():
    if request.method == "GET":
        return render_template("batch.html", model_ready=pipeline.is_ready,
                               model_name=pipeline.model_path.name if pipeline.model_path else "No model loaded")

    if not pipeline.is_ready:
        flash("No trained model is loaded. Train a model first (see README).", "error")
        return redirect(url_for("batch"))

    files = request.files.getlist("images")
    if not files or all(f.filename == "" for f in files):
        flash("No images selected.", "error")
        return redirect(url_for("batch"))

    results = []
    for file in files:
        if not file or file.filename == "":
            continue
        if not allowed_file(file.filename, config.ALLOWED_IMAGE_EXTENSIONS):
            continue
        filename = _unique_name(file.filename)
        upload_path = config.UPLOAD_FOLDER / filename
        file.save(str(upload_path))
        image = cv2.imread(str(upload_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        try:
            r = pipeline.analyze_image(image)
        except Exception:
            continue
        overlay_name = _save_result_image(r["overlay_bgr"], prefix="batch_overlay")
        results.append({
            "filename": file.filename,
            "overlay_image": overlay_name,
            "curvature_text": format_curvature_text(r["curvature_m"]),
            "direction": r["direction"],
            "offset_text": r["offset_text"],
        })

    if not results:
        flash("No images could be processed.", "error")
        return redirect(url_for("batch"))

    return render_template("batch.html", model_ready=pipeline.is_ready,
                           model_name=pipeline.model_path.name if pipeline.model_path else "N/A",
                           results=results)


@app.route("/video", methods=["GET", "POST"])
def video():
    if request.method == "GET":
        return render_template("video.html", model_ready=pipeline.is_ready,
                               model_name=pipeline.model_path.name if pipeline.model_path else "No model loaded")

    if not pipeline.is_ready:
        flash("No trained model is loaded. Train a model first (see README).", "error")
        return redirect(url_for("video"))

    if "video" not in request.files:
        flash("No video file uploaded.", "error")
        return redirect(url_for("video"))

    file = request.files["video"]
    if file.filename == "" or not allowed_file(file.filename, config.ALLOWED_VIDEO_EXTENSIONS):
        flash("Please upload a valid video (mp4, avi, mov, mkv).", "error")
        return redirect(url_for("video"))

    filename = _unique_name(file.filename)
    upload_path = config.UPLOAD_FOLDER / filename
    file.save(str(upload_path))

    cap = cv2.VideoCapture(str(upload_path))
    if not cap.isOpened():
        flash("Could not open the uploaded video.", "error")
        return redirect(url_for("video"))

    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    out_name = f"video_result_{uuid.uuid4().hex[:10]}.mp4"
    out_path = config.RESULTS_FOLDER / out_name
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    # Smoothing buffer for mask predictions
    smooth_window = max(1, int(config.VIDEO_SMOOTHING_WINDOW))
    mask_buffer = []

    frame_count = 0
    start = time.time()
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1

            # Predict
            x, _ = pipeline._preprocess(frame)
            pred = pipeline.model.predict(x, verbose=0)[0].squeeze().astype(np.float32)

            # Smooth predictions across frames
            mask_buffer.append(pred)
            if len(mask_buffer) > smooth_window:
                mask_buffer.pop(0)
            pred_smooth = np.mean(mask_buffer, axis=0)
            mask_small = (pred_smooth > pipeline.threshold).astype(np.uint8) * 255

            # Geometry (on smoothed mask)
            from lane_analysis.curvature import analyze_lane_mask, draw_lane_overlay
            from lane_analysis.vehicle_offset import compute_vehicle_offset, format_offset_text
            geom = analyze_lane_mask(mask_small, debug=False)
            off = compute_vehicle_offset(mask_small)

            # Overlay resized to original frame
            resized_bgr = cv2.resize(frame, (config.IMG_WIDTH, config.IMG_HEIGHT), interpolation=cv2.INTER_LINEAR)
            overlay_small = draw_lane_overlay(resized_bgr, mask_small)
            overlay = cv2.resize(overlay_small, (width, height), interpolation=cv2.INTER_LINEAR)

            # Annotate
            curvature_text = format_curvature_text(geom.center_curvature_m)
            offset_text = format_offset_text(off)
            direction_text = f"Direction: {geom.direction}"
            cv2.putText(overlay, curvature_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(overlay, offset_text, (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(overlay, direction_text, (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

            writer.write(overlay)
    finally:
        cap.release()
        writer.release()

    elapsed = time.time() - start
    return render_template(
        "video.html",
        model_ready=pipeline.is_ready,
        model_name=pipeline.model_path.name if pipeline.model_path else "N/A",
        video_result=out_name,
        frame_count=frame_count,
        elapsed=f"{elapsed:.1f}",
        fps=f"{(frame_count / elapsed) if elapsed > 0 else 0:.2f}",
    )


@app.route("/download/<path:filename>")
def download(filename: str):
    # Only allow downloads from results folder
    safe = secure_filename(Path(filename).name)
    path = config.RESULTS_FOLDER / safe
    if not path.exists():
        flash("File not found.", "error")
        return redirect(url_for("index"))
    return send_file(str(path), as_attachment=True)


@app.route("/results/<path:filename>")
def serve_result(filename: str):
    safe = secure_filename(Path(filename).name)
    path = config.RESULTS_FOLDER / safe
    if not path.exists():
        return ("Not found", 404)
    return send_file(str(path))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "1") == "1"
    print(f"Model loaded: {pipeline.model_path if pipeline.model_path else 'NONE'}")
    print(f"Starting server on http://127.0.0.1:{port}")
    app.run(host="0.0.0.0", port=port, debug=debug)
