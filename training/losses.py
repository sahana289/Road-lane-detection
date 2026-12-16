"""
Losses and metrics for binary lane segmentation.

We use a combined Dice + Binary Cross-Entropy loss:
- BCE provides stable pixel-wise gradients.
- Dice directly optimizes overlap, which helps with class imbalance (lanes are sparse).
"""
import tensorflow as tf
from tensorflow.keras import backend as K


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def dice_coefficient(y_true, y_pred, smooth: float = 1e-6):
    """Dice coefficient (F1-like overlap metric) for soft predictions."""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2.0 * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)


def iou_coefficient(y_true, y_pred, smooth: float = 1e-6):
    """Intersection over Union (Jaccard index) for soft predictions."""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    union = K.sum(y_true_f) + K.sum(y_pred_f) - intersection
    return (intersection + smooth) / (union + smooth)


def precision_metric(y_true, y_pred, smooth: float = 1e-6):
    """Pixel-wise precision for soft predictions."""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    true_positive = K.sum(y_true_f * y_pred_f)
    predicted_positive = K.sum(y_pred_f)
    return (true_positive + smooth) / (predicted_positive + smooth)


def recall_metric(y_true, y_pred, smooth: float = 1e-6):
    """Pixel-wise recall for soft predictions."""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    true_positive = K.sum(y_true_f * y_pred_f)
    actual_positive = K.sum(y_true_f)
    return (true_positive + smooth) / (actual_positive + smooth)


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------

def dice_loss(y_true, y_pred):
    """1 - Dice coefficient."""
    return 1.0 - dice_coefficient(y_true, y_pred)


def bce_dice_loss(y_true, y_pred):
    """
    Combined Binary Cross-Entropy + Dice loss.

    This is the default loss recommended by the project spec.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    # bce has shape (B,H,W) or (B,H,W,1); reduce to scalar per sample
    bce = K.mean(bce)
    d = dice_loss(y_true, y_pred)
    return bce + d


# Convenience dict for model loading
CUSTOM_OBJECTS = {
    "dice_coefficient": dice_coefficient,
    "iou_coefficient": iou_coefficient,
    "precision_metric": precision_metric,
    "recall_metric": recall_metric,
    "dice_loss": dice_loss,
    "bce_dice_loss": bce_dice_loss,
}
