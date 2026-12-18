"""Convert predictions to lossless images without writing files."""
import colorsys

import numpy as np
from PIL import Image

from .segment import Result


def monochrome(mask):
    return Image.fromarray(mask.astype(np.uint8) * 255)


def render(image: Image.Image, result: Result):
    overlay = np.array(image.convert("RGB"), copy=True)
    gallery = []
    for index, (mask, score) in enumerate(zip(result.masks, result.scores, strict=True)):
        hue = (0.45 + index * 0.618) % 1
        color = np.array(colorsys.hsv_to_rgb(hue, 0.85, 1)) * 255
        overlay[mask] = overlay[mask] * 0.45 + color * 0.55
        caption = f"{index + 1} · {result.metric} {score:.3f}"
        gallery.append((monochrome(mask), caption))
    return Image.fromarray(overlay), monochrome(result.union), gallery
