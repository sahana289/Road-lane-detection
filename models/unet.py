"""
Baseline U-Net model for binary lane segmentation.

U-Net architecture (Ronneberger et al., 2015) uses an encoder-decoder structure
with skip connections to combine coarse semantic features with fine spatial detail.
"""
from tensorflow.keras import layers, models


def conv_block(x, filters: int, dropout: float = 0.0):
    """Two 3x3 conv layers with BatchNorm and ReLU."""
    x = layers.Conv2D(filters, 3, padding="same", kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(filters, 3, padding="same", kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    if dropout and dropout > 0:
        x = layers.Dropout(dropout)(x)
    return x


def encoder_block(x, filters: int, dropout: float = 0.0):
    """Conv block followed by max pooling. Returns (feature_map, pooled)."""
    f = conv_block(x, filters, dropout=dropout)
    p = layers.MaxPooling2D((2, 2))(f)
    return f, p


def decoder_block(x, skip, filters: int, dropout: float = 0.0):
    """Upsample, concatenate skip connection, then conv block."""
    x = layers.Conv2DTranspose(filters, (2, 2), strides=(2, 2), padding="same")(x)
    x = layers.Concatenate()([x, skip])
    x = conv_block(x, filters, dropout=dropout)
    return x


def build_unet(
    input_shape=(256, 512, 3),
    base_filters: int = 32,
    dropout: float = 0.1,
) -> models.Model:
    """
    Build a U-Net model.

    Args:
        input_shape: (H, W, C) input image shape.
        base_filters: number of filters in the first encoder block (doubles each level).
        dropout: dropout rate applied in encoder/decoder blocks.

    Returns:
        Keras Model with sigmoid output of shape (H, W, 1).
    """
    inputs = layers.Input(shape=input_shape, name="image")

    # Encoder
    s1, p1 = encoder_block(inputs, base_filters, dropout=0.0)
    s2, p2 = encoder_block(p1, base_filters * 2, dropout=dropout)
    s3, p3 = encoder_block(p2, base_filters * 4, dropout=dropout)
    s4, p4 = encoder_block(p3, base_filters * 8, dropout=dropout)

    # Bottleneck
    b = conv_block(p4, base_filters * 16, dropout=dropout)

    # Decoder
    d4 = decoder_block(b, s4, base_filters * 8, dropout=dropout)
    d3 = decoder_block(d4, s3, base_filters * 4, dropout=dropout)
    d2 = decoder_block(d3, s2, base_filters * 2, dropout=dropout)
    d1 = decoder_block(d2, s1, base_filters, dropout=0.0)

    outputs = layers.Conv2D(1, (1, 1), activation="sigmoid", name="mask")(d1)

    model = models.Model(inputs, outputs, name="unet")
    return model
