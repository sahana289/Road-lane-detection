# Road Lane Detection Using Deep Learning

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20App-000000?logo=flask&logoColor=white)
![License](https://img.shields.io/badge/License-Educational-green)

A deep learning-based **road lane detection** system that performs pixel-level lane segmentation using **U-Net** and **Attention U-Net**, then analyzes the detected lane to estimate **road direction**, **lane curvature**, and **vehicle lateral offset**. The project includes a **Flask web app** for image, batch, and video inference.

**Internship Project ID:** AI-DL-044  
**Project Title:** Road Lane Detection Using Deep Learning (U-Net and Attention U-Net)  
**Demo Video:** https://youtu.be/5689FGBtNtE

---

## Project Overview

Traditional lane detection methods (grayscale, Gaussian blur, Canny edge detection, ROI masking, Hough transform) are fast but often fail in real-world conditions such as shadows, faded lane markings, curves, occlusion, and lighting changes.

This project uses **semantic segmentation** to classify each pixel as *lane* or *non-lane*. Two encoder-decoder CNN models are implemented:

- **U-Net** — baseline segmentation model with skip connections.
- **Attention U-Net** — enhanced model with attention gates to focus on relevant road/lane features and suppress background noise.

The trained models are integrated into a Flask application that displays the original image, predicted lane mask, overlay, and lane geometry outputs.

---

## Features

- Pixel-level road lane segmentation (binary lane mask)
- Baseline **U-Net** and enhanced **Attention U-Net** models
- TuSimple dataset preparation (JSON polylines → binary masks)
- Combined **Binary Cross-Entropy + Dice loss** for imbalanced lane pixels
- Lane geometry analysis:
  - road direction (Left / Straight / Right)
  - lane curvature estimation
  - vehicle lateral offset estimation
- Flask web application:
  - single image detection
  - batch image processing
  - video processing with frame smoothing
  - metrics dashboard
- Evaluation charts and real test metrics (no fabricated values)

---

## Dataset

**TuSimple Lane Detection Dataset**

- Kaggle: https://www.kaggle.com/datasets/manideep1108/tusimple
- Official benchmark: https://github.com/TuSimple/tusimple-benchmark

The dataset contains road images with lane annotations provided as JSON polylines (`lanes` and `h_samples`). During preprocessing, lane points marked as `-2` are ignored and polylines are converted into binary lane masks.

> The dataset is not included in this repository due to size/licensing. Please download it from the official/Kaggle source.

---

## Technologies Used

- **Python**
- **TensorFlow / Keras** — model building and training
- **OpenCV** — image/video processing and overlay visualization
- **Flask** — web application
- **NumPy** — numerical operations
- **Matplotlib** — charts and evaluation plots
- **scikit-learn** — evaluation metrics (ROC-AUC, confusion matrix)

---

## Models

| Model | Description |
|---|---|
| **U-Net** | Encoder-decoder CNN with skip connections for precise pixel-level lane segmentation. |
| **Attention U-Net** | U-Net + Attention Gates in skip connections to emphasize lane regions and reduce background noise. |

---

## Evaluation Metrics

The models were evaluated on the TuSimple test split using:

- Dice Score / Dice Coefficient
- Intersection over Union (IoU)
- Precision
- Recall
- F1-Score
- Pixel Accuracy
- ROC-AUC
- Confusion Matrix (TP, FP, TN, FN)

### Test Results (Actual)

| Metric | U-Net | Attention U-Net |
|---|---:|---:|
| Dice / F1 | 0.2067 | 0.2035 |
| IoU | 0.1152 | 0.1133 |
| Precision | 0.1585 | 0.1558 |
| Recall | 0.2969 | 0.2935 |
| Pixel Accuracy | 0.9603 | 0.9600 |
| ROC-AUC | 0.8992 | 0.8972 |

**Confusion Matrix (test set):**

| Model | TP | FP | TN | FN |
|---|---:|---:|---:|---:|
| U-Net | 245,047 | 1,301,053 | 45,321,569 | 580,395 |
| Attention U-Net | 242,241 | 1,312,495 | 45,310,127 | 583,201 |

> Note: Pixel accuracy is high because lane pixels are a small portion of the image (class imbalance). Dice/IoU/F1 better represent lane segmentation quality.

---

## Screenshots & Results

### Flask App
| Home / Upload | Prediction Result | Metrics Dashboard |
|---|---|---|
| ![Home](outputs/screenshots/app_home_upload.png) | ![Prediction](outputs/screenshots/app_prediction_result.png) | ![Metrics](outputs/screenshots/app_metrics_dashboard.png) |

### Model Evaluation Charts
| Model Comparison | Training Curves |
|---|---|
| ![Comparison](outputs/screenshots/model_comparison.png) | ![Curves](outputs/screenshots/attention_unet_training_curves.png) |

| Confusion Matrix | ROC Curve |
|---|---|
| ![Confusion Matrix](outputs/screenshots/confusion_matrix_attention_unet.png) | ![ROC](outputs/screenshots/roc_curve_attention_unet.png) |

| Qualitative Predictions | Feature/Component Contribution |
|---|---|
| ![Predictions](outputs/screenshots/prediction_overlays_attention_unet.png) | ![Feature Importance](outputs/screenshots/feature_importance_attention_unet.png) |

---

## Project Structure

```text
Road-Lane-Detection/
├── app/                     # Flask web application
│   ├── app.py
│   ├── pipeline.py
│   ├── templates/
│   └── static/
├── models/                  # U-Net and Attention U-Net architectures
├── training/                # Training scripts and loss functions
├── evaluation/              # Metrics, evaluation, visualizations
├── lane_analysis/           # Curvature and vehicle offset estimation
├── scripts/                 # Dataset preparation utilities
├── outputs/
│   ├── checkpoints/         # Saved model/history files (not tracked if large)
│   ├── plots/               # Generated charts and metrics JSON
│   └── screenshots/         # App and result screenshots used in README
├── config.py
├── requirements.txt
└── README.md
```

---

## How to Run

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Create a virtual environment and install dependencies
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

### 3. (Optional) Prepare the TuSimple dataset
Download TuSimple and place it under `dataset/`, then run:
```bash
python scripts/prepare_tusimple.py --source "D:/TuSimple/TUSimple/train_set" --output dataset --resize
```

### 4. (Optional) Train models
```bash
python training/train_unet.py --epochs 30 --batch-size 8
python training/train_attention.py --epochs 30 --batch-size 8
```

### 5. (Optional) Evaluate models
```bash
python evaluation/evaluate.py --model outputs/checkpoints/unet_best.keras --split test --name unet
python evaluation/evaluate.py --model outputs/checkpoints/attention_unet_best.keras --split test --name attention_unet
python evaluation/compare_models.py
```

### 6. Run the Flask app
```bash
python app/app.py
```

Open the local URL shown in the terminal (usually):

```text
http://127.0.0.1:5000
```

---

## Project Demonstration

YouTube Video: https://youtu.be/5689FGBtNtE

---

## Notes

- Curvature and vehicle offset are **approximate estimates** based on pixel-to-meter assumptions in `config.py`. Real-world deployment requires camera calibration and perspective (bird’s-eye view) transform.
- Trained `.keras` model files are large and may not be stored directly in GitHub. Use Git LFS or provide a download link if you want to publish them.
- This project is intended for educational/internship demonstration purposes.

## Acknowledgements

- TuSimple Lane Detection Dataset
- U-Net: Ronneberger et al., MICCAI 2015
- Attention U-Net: Oktay et al., 2018

## Author

**Your Name**  
AI-DL-044 Internship Project
