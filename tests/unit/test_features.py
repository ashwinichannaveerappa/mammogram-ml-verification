"""Feature tests on patterns with known answers: flat patch, checkerboard, stripes."""
import numpy as np
import pandas as pd
import pytest

from mammo.features import (
    FEATURE_NAMES,
    FeatureParams,
    entropy,
    extract_features,
    quantise,
    region_features,
)

PARAMS = FeatureParams(levels=64, distance=1)
ALL = np.ones((20, 20), bool)


def checkerboard(n=20):
    return (np.indices((n, n)).sum(axis=0) % 2).astype(float)


def horizontal_stripes(n=20):
    """Rows alternate 0 and 1: neighbours left-right are equal, up-down differ."""
    return np.repeat((np.arange(n) % 2)[:, None], n, axis=1).astype(float)


def test_eleven_features_in_fixed_order():
    assert len(FEATURE_NAMES) == 11
    assert FEATURE_NAMES[:3] == ["mean", "std", "entropy"]


def test_flat_region_has_no_spread_and_no_contrast():
    f = region_features(np.full((20, 20), 0.4), ALL, PARAMS)
    assert f["mean"] == pytest.approx(0.4)
    assert f["std"] == pytest.approx(0)
    assert f["entropy"] == pytest.approx(0)
    for a in (0, 45, 90, 135):
        assert f[f"contrast_{a}"] == pytest.approx(0)


@pytest.mark.req("REQ-050")
def test_flat_region_correlation_is_defined():
    """Correlation is 0/0 on a flat patch. scikit-image returns 1; we must never return NaN."""
    f = region_features(np.full((20, 20), 0.4), ALL, PARAMS)
    assert all(np.isfinite(f[f"correlation_{a}"]) for a in (0, 45, 90, 135))


def test_checkerboard_texture():
    f = region_features(checkerboard(), ALL, PARAMS)
    # Horizontal and vertical neighbours always differ by the full range.
    assert f["contrast_0"] == pytest.approx(1.0)
    assert f["contrast_90"] == pytest.approx(1.0)
    assert f["correlation_0"] == pytest.approx(-1.0)
    # Diagonal neighbours are always equal.
    assert f["contrast_45"] == pytest.approx(0.0)
    assert f["contrast_135"] == pytest.approx(0.0)


def test_stripes_have_contrast_in_one_direction_only():
    f = region_features(horizontal_stripes(), ALL, PARAMS)
    assert f["contrast_0"] == pytest.approx(0.0)
    assert f["contrast_90"] == pytest.approx(1.0)


def test_first_order_stats_on_two_values():
    img = np.zeros((20, 20))
    img[:, 10:] = 1.0
    f = region_features(img, ALL, PARAMS)
    assert f["mean"] == pytest.approx(0.5)
    assert f["std"] == pytest.approx(0.5)
    assert f["entropy"] == pytest.approx(1.0)     # two equally likely values = 1 bit


def test_pixels_outside_region_do_not_change_features():
    rng = np.random.default_rng(0)
    img = rng.uniform(size=(40, 40))
    region = np.zeros((40, 40), bool)
    region[10:25, 10:25] = True
    other = img.copy()
    other[~region] = rng.uniform(size=(~region).sum())
    assert region_features(img, region, PARAMS) == pytest.approx(region_features(other, region, PARAMS))


def test_flat_region_inside_textured_image_has_no_contrast():
    """A flat region stays texture-free inside a textured image.

    A disc is used because a square fills its bounding box and would hide a leak.
    """
    img = checkerboard(40)
    rows, cols = np.indices((40, 40))
    region = (rows - 20) ** 2 + (cols - 20) ** 2 <= 10 ** 2
    img[region] = 0.4
    f = region_features(img, region, PARAMS)
    for a in (0, 45, 90, 135):
        assert f[f"contrast_{a}"] == pytest.approx(0)


def test_features_do_not_depend_on_region_position():
    rng = np.random.default_rng(1)
    patch = rng.uniform(size=(12, 12))
    a, b = np.zeros((60, 60)), np.zeros((60, 60))
    ra, rb = np.zeros((60, 60), bool), np.zeros((60, 60), bool)
    a[5:17, 5:17], ra[5:17, 5:17] = patch, True
    b[40:52, 30:42], rb[40:52, 30:42] = patch, True
    assert region_features(a, ra, PARAMS) == pytest.approx(region_features(b, rb, PARAMS))


def test_contrast_does_not_depend_on_number_of_levels():
    a = region_features(checkerboard(), ALL, FeatureParams(levels=16))
    b = region_features(checkerboard(), ALL, FeatureParams(levels=128))
    assert a["contrast_0"] == pytest.approx(b["contrast_0"])


def test_quantise_maps_range_to_levels_one_to_n():
    q = quantise(np.array([0.0, 0.5, 1.0]), 64)
    assert q.tolist() == [1, 33, 64]


def test_entropy_of_uniform_256_values_is_8_bits():
    values = (np.arange(256) + 0.5) / 256
    assert entropy(values) == pytest.approx(8.0)


@pytest.mark.req("REQ-050")
def test_rejects_single_pixel_region():
    region = np.zeros((20, 20), bool)
    region[5, 5] = True
    with pytest.raises(ValueError, match="at least 2"):
        region_features(np.full((20, 20), 0.5), region, PARAMS)


def test_rejects_one_pixel_wide_line():
    """A vertical line has no left-right neighbour pairs, so contrast_0 is undefined."""
    region = np.zeros((20, 20), bool)
    region[2:18, 5] = True
    with pytest.raises(ValueError, match="too small or too thin"):
        region_features(np.full((20, 20), 0.5), region, PARAMS)


@pytest.mark.req("REQ-050")
def test_rejects_region_with_wrong_shape():
    with pytest.raises(ValueError, match="shape"):
        region_features(np.full((20, 20), 0.5), np.ones((5, 5), bool), PARAMS)


@pytest.mark.parametrize("levels", [1, 256])
def test_rejects_bad_levels(levels):
    with pytest.raises(ValueError, match="levels"):
        FeatureParams(levels=levels)


def test_extract_features_one_row_per_region_no_missing_values():
    rng = np.random.default_rng(2)
    img = rng.uniform(size=(60, 60))
    labels = np.zeros((60, 60), int)
    labels[5:15, 5:15] = 1
    labels[30:50, 20:40] = 2
    df = extract_features(img, labels, PARAMS)
    assert isinstance(df, pd.DataFrame)
    assert df.label.tolist() == [1, 2]
    assert df.area.tolist() == [100, 400]
    assert list(df.columns[-11:]) == FEATURE_NAMES
    assert not df.isna().any().any()


def test_extract_features_with_no_regions_gives_empty_table():
    df = extract_features(np.full((20, 20), 0.5), np.zeros((20, 20), int), PARAMS)
    assert len(df) == 0
    assert list(df.columns[-11:]) == FEATURE_NAMES


def test_params_load_from_project_config():
    from mammo.config import load_config
    p = FeatureParams.from_config(load_config())
    assert p.levels == 64 and p.distance == 1
