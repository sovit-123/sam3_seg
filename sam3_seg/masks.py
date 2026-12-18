"""Strict binary input validation and SAM 3 prompt conversion."""
import numpy as np
from PIL import Image


def binary_mask(mask, image_size: tuple[int, int]) -> np.ndarray:
    """Return a boolean H×W mask aligned to a PIL (width, height) image."""
    if isinstance(mask, Image.Image) and mask.mode == "P":
        mask = mask.convert("RGBA")
    pixels = np.asarray(mask)
    if pixels.ndim == 3 and pixels.shape[2] in (2, 4):
        if not np.all(pixels[..., -1] == 255):
            raise ValueError("Flatten transparency onto black before uploading the mask.")
        pixels = pixels[..., :-1]
    if pixels.ndim == 3 and pixels.shape[2] in (1, 3):
        if not np.all(pixels == pixels[..., :1]):
            raise ValueError("Use a grayscale or black-and-white mask.")
        pixels = pixels[..., 0]
    if pixels.ndim != 2:
        raise ValueError("Expected a single 2D binary mask.")
    if pixels.shape != image_size[::-1]:
        raise ValueError(f"Mask must match the image at {image_size[0]} × {image_size[1]} pixels.")
    if not (np.isin(pixels, (0, 1)).all() or np.isin(pixels, (0, 255)).all()):
        raise ValueError("Use a lossless mask with values 0/255 or 0/1, without gray edges.")
    if not pixels.any():
        raise ValueError("The mask is empty. Mark foreground pixels in white.")
    return pixels.astype(bool)


def mask_logits(binary: np.ndarray, size: tuple[int, int], strength: float = 10.0) -> np.ndarray:
    """Convert a validated boolean mask to one signed float32 prompt (1,H,W)."""
    if not 0.5 <= strength <= 10:
        raise ValueError("Mask strength must be between 0.5 and 10.")
    height, width = size
    resized = Image.fromarray(binary).resize((width, height), Image.Resampling.NEAREST)
    if not np.asarray(resized).any():
        raise ValueError("Foreground disappeared at model resolution. Try a larger region.")
    # A heuristic for external binary masks, not calibrated model probabilities.
    return np.where(np.asarray(resized), strength, -strength).astype(np.float32)[None]


def distinct_masks(candidates, limit=32, iou_limit=0.8):
    """Keep the highest scoring proposal among near duplicates."""
    kept = []
    for mask, score in sorted(candidates, key=lambda item: item[1], reverse=True):
        area = np.count_nonzero(mask)
        if not area:
            continue
        for other, _, other_area in kept:
            if min(area, other_area) <= iou_limit * max(area, other_area):
                continue
            intersection = np.count_nonzero(mask & other)
            if intersection > iou_limit * (area + other_area - intersection):
                break
        else:
            kept.append((mask, score, area))
            if len(kept) == limit:
                break
    return [(mask, score) for mask, score, _ in kept]
