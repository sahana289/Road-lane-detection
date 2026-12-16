"""
Central configuration for AI-DL-044 Road Lane Detection.

Adjust paths and hyperparameters here so the rest of the project stays consistent.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_DIR = PROJECT_ROOT / "dataset"
CLIPS_DIR = DATASET_DIR / "clips"
LABELS_DIR = DATASET_DIR / "labels"
IMAGES_DIR = DATASET_DIR / "images"
MASKS_DIR = DATASET_DIR / "masks"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CHECKPOINTS_DIR = OUTPUTS_DIR / "checkpoints"
PLOTS_DIR = OUTPUTS_DIR / "plots"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"

# Default model paths (used by the Flask app)
UNET_MODEL_PATH = CHECKPOINTS_DIR / "unet_best.keras"
ATTENTION_UNET_MODEL_PATH = CHECKPOINTS_DIR / "attention_unet_best.keras"

# ---------------------------------------------------------------------------
# Dataset / preprocessing
# ---------------------------------------------------------------------------
# TuSimple original resolution is 1280x720. We resize for training.
ORIG_WIDTH = 1280
ORIG_HEIGHT = 720

IMG_HEIGHT = 256
IMG_WIDTH = 512
IMG_CHANNELS = 3

# Lane drawing thickness when converting polyline annotations to masks.
# Thicker lines make the segmentation task easier to learn on resized images.
LANE_THICKNESS = 5

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
BATCH_SIZE = 8
EPOCHS = 30
LEARNING_RATE = 1e-4
SEED = 42

# Train/val/test split ratios used when building a split from prepared images.
# If you use the official TuSimple split files, the prepare script will respect them.
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

# ---------------------------------------------------------------------------
# Lane geometry (approximate camera assumptions)
# ---------------------------------------------------------------------------
# These are approximate values for perspective/scale estimation. For a real
# vehicle deployment they must be calibrated for the specific camera setup.
# The values follow the common TuSimple pinhole approximation used in tutorials.
YM_PER_PIX = 30 / 720      # meters per pixel in y dimension (road length)
XM_PER_PIX = 3.7 / 700     # meters per pixel in x dimension (lane width ~3.7m)

# Pixels near the bottom of the image used for curvature/offset estimation.
# These are in the RESIZED image coordinate space.
CURVE_Y_EVAL = IMG_HEIGHT - 20

# Number of previous frames to average for video smoothing.
VIDEO_SMOOTHING_WINDOW = 5

# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
UPLOAD_FOLDER = PROJECT_ROOT / "app" / "uploads"
RESULTS_FOLDER = PROJECT_ROOT / "app" / "static" / "results"
ALLOWED_IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "bmp"}
ALLOWED_VIDEO_EXTENSIONS = {"mp4", "avi", "mov", "mkv"}
MAX_CONTENT_LENGTH_MB = 50
