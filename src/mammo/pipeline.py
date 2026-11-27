"""The image-to-features chain in one function, used by training, the dataset builder and robustness tests."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from mammo.features import FeatureParams, extract_features
from mammo.preprocess import PreprocessResult, preprocess
from mammo.segment import SegmentParams, segment


@dataclass(frozen=True)
class Candidates:
    pre: PreprocessResult
    labels: np.ndarray          # 0 = background, 1..N = candidate regions
    features: pd.DataFrame      # one row per region


def extract_candidates(img: np.ndarray, cfg: dict) -> Candidates:
    pre = preprocess(img, cfg)
    labels = segment(pre.image, pre.mask, SegmentParams.from_config(cfg))
    feats = extract_features(pre.image, labels, FeatureParams.from_config(cfg))
    return Candidates(pre=pre, labels=labels, features=feats)


def align_mask(mask: np.ndarray, pre: PreprocessResult) -> np.ndarray:
    """Flip a ground-truth mask the same way preprocessing flipped the image."""
    return np.fliplr(mask) if pre.flipped else mask
