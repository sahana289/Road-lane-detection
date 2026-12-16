"""
Attention U-Net for binary lane segmentation.

Extends U-Net with additive attention gates on skip connections (Oktay et al., 2018).
Attention gates learn to suppress irrelevant background activations and highlight
salient lane features, which is useful when lane pixels are sparse.
"""
from tensorflow.keras import layers, models

from models.unet import conv_block, encoder_block


def attention_gate(x, gating, filters: int):
    """
    Additive attention gate.

    Args:
        x: skip-connection feature map from encoder (higher spatial resolution).
        gating: gating signal from decoder (coarser, provides context).
        filters: number of intermediate filters.

    Returns:
        Attention-weighted skip features (same spatial size as x).
    """
    # Project skip features
    theta_x = layers.Conv2D(filters, (1, 1), strides=(1, 1), padding="same")(x)
    theta_x = layers.BatchNormalization()(theta_x)

    # Project gating signal
    phi_g = layers.Conv2D(filters, (1, 1), strides=(1, 1), padding="same")(gating)
    phi_g = layers.BatchNormalization()(phi_g)

    # Combine
    add = layers.Add()([theta_x, phi_g])
    act = layers.Activation("relu")(add)

    # Attention coefficients
    psi = layers.Conv2D(1, (1, 1), strides=(1, 1), padding="same")(act)
    psi = layers.Activation("sigmoid")(psi)

    # Gate the skip connection
    out = layers.Multiply()([x, psi])
    return out


def decoder_block_attn(x, skip, filters: int, dropout: float = 0.0):
    """Upsample, apply attention gate to skip, concatenate, then conv block."""
    x = layers.Conv2DTranspose(filters, (2, 2), strides=(2, 2), padding="same")(x)
    attn_skip = attention_gate(skip, gating=x, filters=filters)
    x = layers.Concatenate()([x, attn_skip])
    x = conv_block(x, filters, dropout=dropout)
    return x


def build_attention_unet(
    input_shape=(256, 512, 3),
    base_filters: int = 32,
    dropout: float = 0.1,
) -> models.Model:
    """
    Build an Attention U-Net model.

    Args:
        input_shape: (H, W, C) input image shape.
        base_filters: number of filters in the first encoder block.
        dropout: dropout rate.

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

    # Decoder with attention gates
    d4 = decoder_block_attn(b, s4, base_filters * 8, dropout=dropout)
    d3 = decoder_block_attn(d4, s3, base_filters * 4, dropout=dropout)
    d2 = decoder_block_attn(d3, s2, base_filters * 2, dropout=dropout)
    d1 = decoder_block_attn(d2, s1, base_filters, dropout=0.0)

    outputs = layers.Conv2D(1, (1, 1), activation="sigmoid", name="mask")(d1)

    model = models.Model(inputs, outputs, name="attention_unet")
    return model
