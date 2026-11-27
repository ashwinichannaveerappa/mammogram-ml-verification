"""Preprocessing: validate the input, flip, remove the background, apply CLAHE.

All functions take and return greyscale float images in [0, 1] and do not change their input.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from skimage import exposure, measure


@dataclass(frozen=True)
class PreprocessResult:
    image: np.ndarray    # enhanced image, background set to 0
    mask: np.ndarray     # True where breast tissue is
    flipped: bool        # True if the image was mirrored left-right


def validate_image(img: np.ndarray) -> None:
    """Raise ValueError if img is not a 2D float image with finite values in [0, 1]."""
    if not isinstance(img, np.ndarray):
        raise ValueError(f"Expected a numpy array, got {type(img).__name__}")
    if img.ndim != 2:
        raise ValueError(f"Expected a 2D greyscale image, got shape {img.shape}")
    if img.size == 0:
        raise ValueError("Image is empty")
    if not np.issubdtype(img.dtype, np.floating):
        raise ValueError(f"Expected a float image scaled to [0, 1], got dtype {img.dtype}")
    if not np.all(np.isfinite(img)):
        raise ValueError("Image contains NaN or infinite values")
    if img.min() < 0 or img.max() > 1:
        raise ValueError(f"Pixel values must be in [0, 1], got [{img.min():.3f}, {img.max():.3f}]")


def breast_side(img: np.ndarray) -> str:
    """Return 'left' or 'right': the brighter half, where the chest wall is."""
    validate_image(img)
    half = img.shape[1] // 2
    return "left" if img[:, :half].sum() >= img[:, -half:].sum() else "right"


def auto_flip(img: np.ndarray) -> tuple[np.ndarray, bool]:
    """Mirror the image so the chest wall is on the left. Returns (image, flipped)."""
    if breast_side(img) == "right":
        return np.fliplr(img).copy(), True
    return img.copy(), False


def breast_mask(img: np.ndarray, threshold: float) -> np.ndarray:
    """Boolean breast mask: pixels above threshold * max, largest region only, holes filled."""
    validate_image(img)
    if not 0 < threshold < 1:
        raise ValueError(f"threshold must be between 0 and 1, got {threshold}")
    peak = img.max()
    if peak == 0:
        raise ValueError("Image is completely black: no breast tissue found")
    foreground = img > threshold * peak
    labels = measure.label(foreground, connectivity=2)
    if labels.max() == 0:
        raise ValueError("No pixels above the background threshold")
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0                      # label 0 is the background
    largest = labels == sizes.argmax()
    return ndi.binary_fill_holes(largest)


def remove_background(img: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Set everything outside the breast to 0. Returns (image, mask)."""
    mask = breast_mask(img, threshold)
    return np.where(mask, img, 0.0), mask


def enhance_contrast(img: np.ndarray, clip_limit: float, kernel_size: int,
                     mask: np.ndarray | None = None) -> np.ndarray:
    """CLAHE. Pixels outside `mask`, if given, are set back to 0."""
    validate_image(img)
    out = exposure.equalize_adapthist(img, kernel_size=kernel_size, clip_limit=clip_limit)
    out = np.clip(out, 0.0, 1.0).astype(np.float64)
    if mask is not None:
        if mask.shape != img.shape:
            raise ValueError(f"Mask shape {mask.shape} does not match image shape {img.shape}")
        out = np.where(mask, out, 0.0)
    return out


def preprocess(img: np.ndarray, cfg: dict) -> PreprocessResult:
    """Run the full preprocessing chain with settings from the 'preprocess' config section."""
    p = cfg["preprocess"]
    flipped_img, flipped = auto_flip(img)
    clean, mask = remove_background(flipped_img, p["background_threshold"])
    enhanced = enhance_contrast(clean, p["clahe_clip_limit"], p["clahe_kernel_size"], mask)
    return PreprocessResult(image=enhanced, mask=mask, flipped=flipped)
