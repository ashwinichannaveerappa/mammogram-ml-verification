"""Label candidate regions from the lesion masks.

A region is a lesion (target = 1) if at least `min_overlap` of its pixels are inside the mask.
"""
import numpy as np
import pandas as pd
from skimage import measure


def label_candidates(features: pd.DataFrame, labels: np.ndarray, lesion_mask: np.ndarray,
                     min_overlap: float) -> pd.DataFrame:
    """Add 'overlap' (fraction of the region inside the lesion mask) and 'target' (0 or 1)."""
    if labels.shape != lesion_mask.shape:
        raise ValueError(f"Label image {labels.shape} and lesion mask {lesion_mask.shape} differ in shape")
    if not 0 < min_overlap <= 1:
        raise ValueError("min_overlap must be in (0, 1]")
    out = features.copy()
    if out.empty:
        out["overlap"] = pd.Series(dtype=float)
        out["target"] = pd.Series(dtype=int)
        return out
    area = np.bincount(labels.ravel())
    inside = np.bincount(labels.ravel(), weights=lesion_mask.ravel().astype(float), minlength=len(area))
    frac = inside / np.maximum(area, 1)
    out["overlap"] = frac[out["label"].to_numpy()]
    out["target"] = (out["overlap"] >= min_overlap).astype(int)
    return out


def lesion_hits(labels: np.ndarray, lesion_mask: np.ndarray, positive_labels: list[int]) -> tuple[int, int]:
    """Return (lesions hit by at least one positive region, total lesions in the mask)."""
    lesions = measure.label(lesion_mask, connectivity=2)
    n = int(lesions.max())
    if n == 0:
        return 0, 0
    positive = np.isin(labels, positive_labels) & (labels > 0)
    hit = np.unique(lesions[positive & (lesions > 0)])
    return int(len(hit)), n
