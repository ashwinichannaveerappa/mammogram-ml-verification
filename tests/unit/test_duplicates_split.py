"""Unit tests for near-duplicate detection and the grouped split."""
import numpy as np
import pandas as pd
import pytest

from mammo.duplicates import duplicate_groups, near_duplicate_pairs
from mammo.split import assign_holdout, cv_folds


@pytest.mark.req("REQ-002")
def test_near_duplicates_found_and_different_images_not():
    rng = np.random.default_rng(0)
    a = rng.uniform(size=(64, 64))
    thumbs = {"IMG001": a, "IMG002": a + 0.001 * rng.normal(size=a.shape),
              "IMG003": rng.uniform(size=(64, 64)), "IMG004": a * 0.5 + 0.2}   # brightness change = same image
    pairs = {(x, y) for x, y, _ in near_duplicate_pairs(thumbs, 0.99)}
    assert pairs == {("IMG001", "IMG002"), ("IMG001", "IMG004"), ("IMG002", "IMG004")}


@pytest.mark.req("REQ-002")
def test_duplicate_groups_are_transitive():
    groups = duplicate_groups(["A", "B", "C", "D"], [("A", "B", 1.0), ("B", "C", 1.0)])
    assert groups == {"A": "A", "B": "A", "C": "A", "D": "D"}


def image_frame(n=80, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"image_id": [f"IMG{i:03d}" for i in range(n)],
                         "abnormal": rng.uniform(size=n) < 0.5,
                         "severity": rng.choice(["B", "M", None], size=n)})


@pytest.mark.req("REQ-001")
def test_holdout_keeps_groups_together_and_is_reproducible():
    df = image_frame()
    groups = df.image_id.where(df.index % 10 != 1, df.image_id.shift(1))     # pair images 0-1, 10-11, ...
    a = assign_holdout(df, groups, 0.25, seed=42)
    b = assign_holdout(df, groups, 0.25, seed=42)
    assert (a == b).all()
    assert df.assign(split=a, g=groups).groupby("g").split.nunique().max() == 1
    assert 0.15 < (a == "test").mean() < 0.35


@pytest.mark.req("REQ-001")
def test_cv_folds_never_split_an_image():
    regions = pd.DataFrame({"image_id": np.repeat([f"IMG{i:03d}" for i in range(40)], 5),
                            "target": np.tile([1, 0, 0, 0, 0], 40)})
    for train_idx, val_idx in cv_folds(regions, 5, seed=0):
        assert not set(regions.image_id.iloc[train_idx]) & set(regions.image_id.iloc[val_idx])
