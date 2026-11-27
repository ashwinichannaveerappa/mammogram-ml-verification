"""Segmentation: find candidate regions in a preprocessed image.

Steps: smooth with a grey-level opening, find h-domes, grow regions from the extended
maxima, then drop regions outside the breast, too small or too large.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from skimage import measure, morphology
from skimage.segmentation import relabel_sequential

from mammo.preprocess import validate_image


@dataclass(frozen=True)
class SegmentParams:
    smooth_radius: int
    h: float
    dome_fraction: float
    min_area: int
    max_diameter: float

    def __post_init__(self):
        if self.smooth_radius < 0:
            raise ValueError("smooth_radius must be 0 or more")
        if not 0 < self.h < 1:
            raise ValueError("h must be between 0 and 1")
        if not 0 < self.dome_fraction <= 1:
            raise ValueError("dome_fraction must be in (0, 1]")
        if self.min_area < 1:
            raise ValueError("min_area must be at least 1")
        if self.max_diameter <= 0:
            raise ValueError("max_diameter must be positive")

    @classmethod
    def from_config(cls, cfg: dict) -> "SegmentParams":
        return cls(**cfg["segment"])


def smooth(img: np.ndarray, radius: int) -> np.ndarray:
    """Grey-level opening with a disk. Removes bright details smaller than the disk."""
    if radius == 0:
        return img.copy()
    return morphology.opening(img, morphology.disk(radius))


def h_domes(img: np.ndarray, h: float) -> np.ndarray:
    """Height of each pixel above the reconstruction of (img - h). Bumps give domes up to h high."""
    seed = np.clip(img - h, 0, None)
    background = morphology.reconstruction(seed, img, method="dilation")
    return img - background


def segment(img: np.ndarray, mask: np.ndarray, params: SegmentParams) -> np.ndarray:
    """Label image: 0 for background, 1..N for candidate regions, in a fixed order."""
    validate_image(img)
    if mask.shape != img.shape:
        raise ValueError(f"Mask shape {mask.shape} does not match image shape {img.shape}")
    mask = mask.astype(bool)

    smoothed = smooth(img, params.smooth_radius)
    domes = h_domes(smoothed, params.h)
    seeds = morphology.h_maxima(smoothed, params.h).astype(bool) & mask
    candidates = (domes >= params.dome_fraction * params.h) & mask

    labels = measure.label(candidates, connectivity=2)
    keep = np.zeros(labels.max() + 1, dtype=bool)
    for region in measure.regionprops(labels):
        has_seed = seeds[tuple(region.coords.T)].any()
        size_ok = region.area >= params.min_area and region.equivalent_diameter_area <= params.max_diameter
        keep[region.label] = has_seed and size_ok
    filtered = np.where(keep[labels], labels, 0)
    relabelled, _, _ = relabel_sequential(filtered)
    return relabelled


def region_table(labels: np.ndarray) -> pd.DataFrame:
    """One row per region: label, area, centroid and equivalent diameter."""
    rows = [dict(label=r.label, area=int(r.area),
                 centroid_row=float(r.centroid[0]), centroid_col=float(r.centroid[1]),
                 diameter=float(r.equivalent_diameter_area))
            for r in measure.regionprops(labels)]
    return pd.DataFrame(rows, columns=["label", "area", "centroid_row", "centroid_col", "diameter"])
