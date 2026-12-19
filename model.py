"""CNN architectures for binary fracture classification.

The model outputs one number: the probability that the X-ray shows a fracture.

Architectures
  mobilenetv2   Transfer learning, light and fast (default).
  densenet121   Transfer learning, heavier, often stronger on radiographs.
  cnn           A small CNN trained from scratch.
"""
from __future__ import annotations

import keras
from keras import layers

from preprocessing import IMG_SIZE

ARCHITECTURES = ("mobilenetv2", "densenet121", "cnn")

# ImageNet channel statistics expected by DenseNet.
_DENSENET_MEAN = [0.485, 0.456, 0.406]
_DENSENET_VARIANCE = [0.229**2, 0.224**2, 0.225**2]


def build_augmentation(seed: int = 42) -> keras.Sequential:
    """Mild, anatomy-preserving augmentation. Applied to training images only."""
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal", seed=seed),
            layers.RandomRotation(0.04, fill_mode="constant", seed=seed),
            layers.RandomZoom(0.1, fill_mode="constant", seed=seed),
            layers.RandomTranslation(0.06, 0.06, fill_mode="constant", seed=seed),
            layers.RandomContrast(0.15, value_range=(0.0, 1.0), seed=seed),
        ],
        name="augmentation",
    )


def build_model(arch: str = "mobilenetv2", pretrained: bool = True):
    """Return (model, backbone). `backbone` is None for the from-scratch CNN."""
    if arch not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture '{arch}'. Choose from {ARCHITECTURES}.")

    shape = (IMG_SIZE, IMG_SIZE, 3)
    inputs = keras.Input(shape=shape, name="xray")
    backbone = None

    if arch == "cnn":
        x = inputs
        for filters in (32, 64, 128, 256):
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
            # low momentum so inference statistics keep up on small datasets
            x = layers.BatchNormalization(momentum=0.9)(x)
            x = layers.ReLU()(x)
            x = layers.MaxPooling2D()(x)
    else:
        weights = "imagenet" if pretrained else None
        if arch == "mobilenetv2":
            x = layers.Rescaling(2.0, offset=-1.0)(inputs)  # [0,1] -> [-1,1]
            constructor = keras.applications.MobileNetV2
        else:
            x = layers.Normalization(mean=_DENSENET_MEAN, variance=_DENSENET_VARIANCE)(inputs)
            constructor = keras.applications.DenseNet121
        backbone = constructor(include_top=False, weights=weights, input_shape=shape)
        backbone.trainable = not pretrained
        # With pretrained weights, batch-norm statistics stay frozen throughout.
        x = backbone(x, training=False) if pretrained else backbone(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.35)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="fracture_probability")(x)
    return keras.Model(inputs, outputs, name=f"fracture_{arch}"), backbone


def compile_model(model: keras.Model, learning_rate: float) -> keras.Model:
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[keras.metrics.BinaryAccuracy(name="accuracy"), keras.metrics.AUC(name="auc")],
    )
    return model


def unfreeze_top(backbone: keras.Model, count: int) -> None:
    """Make the last `count` backbone layers trainable, except batch-norm layers."""
    backbone.trainable = True
    boundary = len(backbone.layers) - count
    for index, layer in enumerate(backbone.layers):
        layer.trainable = index >= boundary and not isinstance(layer, layers.BatchNormalization)
