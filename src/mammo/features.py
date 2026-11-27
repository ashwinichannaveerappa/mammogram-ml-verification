"""11 features per candidate region: mean, std, entropy, and GLCM contrast and
correlation at 0, 45, 90 and 135 degrees.

Only pixel pairs inside the region are counted (level 0 is reserved for outside pixels).
Contrast is divided by (levels - 1)^2 so it lies in [0, 1].
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from skimage import measure
from skimage.feature import graycomatrix, graycoprops

from mammo.preprocess import validate_image

ANGLES_DEG = (0, 45, 90, 135)
FEATURE_NAMES = (
    ["mean", "std", "entropy"]
    + [f"contrast_{a}" for a in ANGLES_DEG]
    + [f"correlation_{a}" for a in ANGLES_DEG]
)


@dataclass(frozen=True)
class FeatureParams:
    levels: int = 64
    distance: int = 1

    def __post_init__(self):
        if not 2 <= self.levels <= 255:
            raise ValueError("levels must be between 2 and 255")
        if self.distance < 1:
            raise ValueError("distance must be at least 1")

    @classmethod
    def from_config(cls, cfg: dict) -> "FeatureParams":
        f = cfg["features"]
        if list(f["glcm_angles_deg"]) != list(ANGLES_DEG):
            raise ValueError(f"Only angles {ANGLES_DEG} are supported")
        return cls(levels=f["glcm_levels"], distance=f["glcm_distance"])


def entropy(values: np.ndarray, bins: int = 256) -> float:
    """Shannon entropy in bits of a 256-bin histogram over [0, 1], as MATLAB's entropy()."""
    hist, _ = np.histogram(values, bins=bins, range=(0.0, 1.0))
    p = hist[hist > 0] / hist.sum()
    return float(-(p * np.log2(p)).sum())


def quantise(values: np.ndarray, levels: int) -> np.ndarray:
    """Map [0, 1] to integer levels 1..levels. Level 0 is kept free for 'outside the region'."""
    return (np.rint(values * (levels - 1)) + 1).astype(np.uint8)


def glcm_features(img: np.ndarray, region: np.ndarray, params: FeatureParams) -> dict:
    """Contrast and correlation at the four angles, counting only pairs inside the region."""
    rows, cols = np.nonzero(region)
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    crop, crop_mask = img[r0:r1, c0:c1], region[r0:r1, c0:c1]
    q = np.where(crop_mask, quantise(crop, params.levels), 0).astype(np.uint8)

    glcm = graycomatrix(q, distances=[params.distance], angles=np.deg2rad(ANGLES_DEG),
                        levels=params.levels + 1, symmetric=True, normed=False)
    glcm = glcm[1:, 1:, :, :].astype(np.float64)        # drop pairs that touch level 0
    totals = glcm.sum(axis=(0, 1), keepdims=True)
    if np.any(totals == 0):
        raise ValueError("Region has no neighbouring pixel pairs in some direction; it is too small or too thin")
    glcm /= totals

    contrast = graycoprops(glcm, "contrast")[0] / (params.levels - 1) ** 2
    correlation = graycoprops(glcm, "correlation")[0]
    out = {f"contrast_{a}": float(c) for a, c in zip(ANGLES_DEG, contrast, strict=True)}
    out.update({f"correlation_{a}": float(c) for a, c in zip(ANGLES_DEG, correlation, strict=True)})
    return out


def region_features(img: np.ndarray, region: np.ndarray, params: FeatureParams) -> dict:
    """All 11 features for one region (a boolean mask the same shape as img)."""
    validate_image(img)
    if region.shape != img.shape:
        raise ValueError(f"Region shape {region.shape} does not match image shape {img.shape}")
    region = region.astype(bool)
    if region.sum() < 2:
        raise ValueError("Region must contain at least 2 pixels")
    values = img[region]
    feats = {"mean": float(values.mean()), "std": float(values.std()), "entropy": entropy(values)}
    feats.update(glcm_features(img, region, params))
    return feats


def extract_features(img: np.ndarray, labels: np.ndarray, params: FeatureParams) -> pd.DataFrame:
    """One row per labelled region: label, area, centroid, then the 11 features in FEATURE_NAMES order."""
    rows = []
    for r in measure.regionprops(labels):
        feats = region_features(img, labels == r.label, params)
        rows.append({"label": r.label, "area": int(r.area),
                     "centroid_row": float(r.centroid[0]), "centroid_col": float(r.centroid[1]),
                     **feats})
    columns = ["label", "area", "centroid_row", "centroid_col", *FEATURE_NAMES]
    return pd.DataFrame(rows, columns=columns)
