"""Unit tests for metrics, threshold choice and bootstrap confidence intervals."""
import numpy as np
import pandas as pd
import pytest

from mammo.evaluate import (
    bootstrap_ci,
    confusion,
    false_positives_per_image,
    image_level,
    metrics_at,
    threshold_for_sensitivity,
)


def test_confusion_counts():
    assert confusion([1, 1, 0, 0, 1], [1, 0, 1, 0, 1]) == dict(tp=2, fp=1, fn=1, tn=1)


def test_metrics_reproduce_the_2010_result():
    """TP 8, FP 20, FN 2, TN 95 gave sensitivity 80% and specificity 82.6% in the thesis."""
    y = np.array([1] * 10 + [0] * 115)
    pred = np.array([1] * 8 + [0] * 2 + [1] * 20 + [0] * 95)
    m = metrics_at(y, pred.astype(float), 0.5)
    assert m["sensitivity"] == pytest.approx(0.80)
    assert m["specificity"] == pytest.approx(0.826, abs=1e-3)


def test_undefined_metric_is_nan_not_zero():
    m = metrics_at(np.zeros(5), np.linspace(0, 1, 5), 0.5)
    assert np.isnan(m["sensitivity"]) and np.isnan(m["roc_auc"])


def test_threshold_reaches_target_sensitivity_and_is_highest_such():
    rng = np.random.default_rng(0)
    y = rng.uniform(size=500) < 0.2
    s = rng.normal(size=500) + y
    thr = threshold_for_sensitivity(y, s, 0.8)
    assert metrics_at(y, s, thr)["sensitivity"] >= 0.8
    assert metrics_at(y, s, np.nextafter(thr, np.inf))["sensitivity"] < 0.8


def test_threshold_needs_positives():
    with pytest.raises(ValueError):
        threshold_for_sensitivity(np.zeros(5), np.ones(5), 0.8)


def regions(n_images=60, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_images):
        abnormal = i % 2 == 0
        for r in range(10):
            target = int(abnormal and r == 0)
            rows.append(dict(image_id=f"IMG{i:03d}", image_abnormal=abnormal, target=target,
                             score=rng.normal() + 2 * target))
    return pd.DataFrame(rows)


def test_bootstrap_ci_contains_point_estimate_and_is_reproducible():
    df = regions()
    a = bootstrap_ci(df, "score", 1.0, 300, 0.95, seed=1)
    b = bootstrap_ci(df, "score", 1.0, 300, 0.95, seed=1)
    assert a == b
    point = metrics_at(df.target.to_numpy(), df.score.to_numpy(), 1.0)
    for k in ("sensitivity", "specificity", "roc_auc"):
        assert a[k][0] <= point[k] <= a[k][1]


def test_bootstrap_by_image_is_wider_than_by_region_for_clustered_data():
    """Regions in an image share a score shift. Resampling regions would hide that; images do not."""
    df = regions()
    shift = df.groupby("image_id").score.transform(lambda s: np.random.default_rng(len(s)).normal() * 0 + s.mean())
    df["score"] = df.score + 2 * (shift - shift.mean())
    by_image = bootstrap_ci(df, "score", 1.0, 300, 0.95, seed=0)
    by_region = bootstrap_ci(df.assign(row=range(len(df))), "score", 1.0, 300, 0.95, seed=0, group_col="row")
    width = lambda ci: ci["roc_auc"][1] - ci["roc_auc"][0]  # noqa: E731
    assert width(by_image) > width(by_region)


def test_image_level_uses_metadata_truth_and_max_score():
    df = pd.DataFrame(dict(image_id=["A", "A", "B"], image_abnormal=[True, True, False],
                           target=[0, 0, 0], score=[0.2, 0.9, 0.5]))
    img = image_level(df, "score").set_index("image_id")
    assert img.loc["A", "target"] == 1, "abnormal image counts as positive even if no lesion region was found"
    assert img.loc["A", "score"] == 0.9


def test_false_positives_per_image():
    df = pd.DataFrame(dict(image_id=["A", "A", "B", "B"], target=[1, 0, 0, 0], score=[0.9, 0.8, 0.7, 0.1]))
    assert false_positives_per_image(df, "score", 0.5) == 1.0
