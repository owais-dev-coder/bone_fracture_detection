"""Image loading and preprocessing, shared by training and inference.

Both train.py and app.py go through these functions, so the model always sees
uploaded images prepared exactly the way its training images were.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

IMG_SIZE = 224
ALLOWED_FORMATS = {"JPEG", "PNG"}
MIN_SIDE = 64
MAX_PIXELS = 40_000_000
# Radiographs are close to greyscale. This is the largest average gap between the
# R, G and B channels (0-255) accepted from an upload; tinted films stay below it.
MAX_COLOUR_SPREAD = 30.0


class InvalidImageError(ValueError):
    """The file cannot be analysed. The message is safe to show to users."""


def _to_grayscale(img: Image.Image, reject_colour: bool) -> Image.Image:
    # 16-bit and float images (common for exported radiographs) must be rescaled;
    # a plain convert("L") would clip them to white.
    if img.mode.startswith("I") or img.mode == "F":
        arr = np.asarray(img, dtype=np.float32)
        low, high = float(arr.min()), float(arr.max())
        arr = (arr - low) / max(high - low, 1e-6) * 255.0
        return Image.fromarray(arr.astype(np.uint8))

    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        rgba = img.convert("RGBA")
        black = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
        img = Image.alpha_composite(black, rgba)

    if reject_colour and img.mode != "L":
        sample = img.convert("RGB")
        sample.thumbnail((128, 128))
        rgb = np.asarray(sample, dtype=np.int16)
        if float((rgb.max(axis=2) - rgb.min(axis=2)).mean()) > MAX_COLOUR_SPREAD:
            raise InvalidImageError(
                "This looks like a colour photo, not an X-ray. Upload a radiograph."
            )

    return img.convert("L")


def load_xray(source, *, reject_colour: bool = True) -> Image.Image:
    """Open and validate an X-ray (path, bytes or file object) as 8-bit greyscale."""
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    try:
        with Image.open(source) as img:
            if img.format not in ALLOWED_FORMATS:
                raise InvalidImageError("Use a JPG, JPEG or PNG image.")
            if img.width * img.height > MAX_PIXELS:
                raise InvalidImageError("This image is too large. Use one under 40 megapixels.")
            if min(img.size) < MIN_SIDE:
                raise InvalidImageError(
                    f"This image is too small. Each side needs at least {MIN_SIDE} pixels."
                )
            img.load()
            gray = _to_grayscale(ImageOps.exif_transpose(img), reject_colour)
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError,
            ValueError, SyntaxError) as exc:
        raise InvalidImageError("This file is damaged or is not a readable image.") from exc

    if float(np.asarray(gray).std()) < 4.0:
        raise InvalidImageError("This image is blank, so there is nothing to analyze.")
    return gray


def letterbox(gray: Image.Image) -> np.ndarray:
    """Resize to 224x224, keeping the aspect ratio and padding with black."""
    boxed = ImageOps.pad(
        gray, (IMG_SIZE, IMG_SIZE), method=Image.Resampling.BILINEAR, color=0
    )
    return np.asarray(boxed, dtype=np.uint8)


def normalize(batch: np.ndarray) -> np.ndarray:
    """(N, 224, 224) uint8 -> (N, 224, 224, 3) float32 in [0, 1]."""
    scaled = batch.astype(np.float32) / 255.0
    return np.repeat(scaled[..., np.newaxis], 3, axis=-1)


def to_model_input(gray: Image.Image) -> np.ndarray:
    """A single validated X-ray as a model-ready batch of one."""
    return normalize(letterbox(gray)[np.newaxis])
