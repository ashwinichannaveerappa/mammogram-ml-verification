"""Unit tests for mammo.segment on synthetic images with known regions."""
import numpy as np
import pytest

from mammo.segment import SegmentParams, h_domes, region_table, segment, smooth

SIZE = 200
PARAMS = SegmentParams(smooth_radius=2, h=0.12, dome_fraction=0.5, min_area=20, max_diameter=40)
BACKGROUND = 0.3


def disk(img, centre, radius, value):
    rows, cols = np.mgrid[:img.shape[0], :img.shape[1]]
    img[(rows - centre[0]) ** 2 + (cols - centre[1]) ** 2 <= radius ** 2] = value


@pytest.fixture
def scene():
    """Flat tissue with a clear mass, a speck, a faint bump and a mass outside the breast."""
    rng = np.random.default_rng(0)
    img = BACKGROUND + 0.003 * rng.standard_normal((SIZE, SIZE))
    disk(img, (60, 100), 10, 0.6)      # clear mass: 0.3 above tissue, well above h
    img[150, 150] = 0.95               # single bright pixel: removed by smoothing
    disk(img, (150, 80), 10, 0.35)     # faint bump: only 0.05 above tissue, below h
    disk(img, (100, 15), 8, 0.6)       # bright blob outside the breast mask
    mask = np.ones((SIZE, SIZE), bool)
    mask[:, :30] = False
    return np.clip(img, 0, 1), mask


def test_finds_exactly_the_clear_mass(scene):
    img, mask = scene
    labels = segment(img, mask, PARAMS)
    table = region_table(labels)
    assert len(table) == 1
    assert table.centroid_row[0] == pytest.approx(60, abs=1)
    assert table.centroid_col[0] == pytest.approx(100, abs=1)


def test_found_region_covers_the_mass(scene):
    img, mask = scene
    labels = segment(img, mask, PARAMS)
    expected_area = np.pi * 10 ** 2
    assert (labels > 0).sum() == pytest.approx(expected_area, rel=0.15)


def test_ignores_regions_outside_breast_mask(scene):
    img, mask = scene
    labels = segment(img, mask, PARAMS)
    assert not labels[~mask].any()


def test_removes_region_larger_than_max_diameter():
    img = np.full((SIZE, SIZE), BACKGROUND)
    disk(img, (100, 100), 40, 0.6)     # diameter 80 > 40
    labels = segment(img, np.ones_like(img, bool), PARAMS)
    assert labels.max() == 0


def test_removes_region_smaller_than_min_area():
    img = np.full((SIZE, SIZE), BACKGROUND)
    disk(img, (100, 100), 2, 0.6)      # area about 13 < 20, and survives smoothing radius 2
    labels = segment(img, np.ones_like(img, bool), PARAMS)
    assert labels.max() == 0


def test_bump_lower_than_h_is_not_a_candidate():
    """A bump between h/2 and h has no seed, so it is dropped."""
    img = np.full((SIZE, SIZE), BACKGROUND)
    disk(img, (100, 100), 10, BACKGROUND + 0.09)
    labels = segment(img, np.ones_like(img, bool), PARAMS)
    assert labels.max() == 0


def test_flat_image_has_no_regions():
    img = np.full((SIZE, SIZE), BACKGROUND)
    assert segment(img, np.ones_like(img, bool), PARAMS).max() == 0


def test_two_masses_get_two_labels():
    img = np.full((SIZE, SIZE), BACKGROUND)
    disk(img, (50, 50), 8, 0.6)
    disk(img, (150, 150), 8, 0.6)
    labels = segment(img, np.ones_like(img, bool), PARAMS)
    assert sorted(np.unique(labels)) == [0, 1, 2]


def test_labels_are_consecutive_and_deterministic(scene):
    img, mask = scene
    a = segment(img, mask, PARAMS)
    b = segment(img, mask, PARAMS)
    np.testing.assert_array_equal(a, b)
    assert list(np.unique(a)) == list(range(a.max() + 1))


def test_does_not_modify_inputs(scene):
    img, mask = scene
    img_before, mask_before = img.copy(), mask.copy()
    segment(img, mask, PARAMS)
    np.testing.assert_array_equal(img, img_before)
    np.testing.assert_array_equal(mask, mask_before)


def test_h_domes_is_zero_on_flat_and_h_on_high_plateau():
    img = np.full((50, 50), BACKGROUND)
    disk(img, (25, 25), 5, 0.6)
    domes = h_domes(img, 0.12)
    assert domes[0, 0] == pytest.approx(0)
    assert domes[25, 25] == pytest.approx(0.12)


def test_smooth_removes_small_bright_speck():
    img = np.full((30, 30), BACKGROUND)
    img[15, 15] = 1.0
    assert smooth(img, 2)[15, 15] == pytest.approx(BACKGROUND)


@pytest.mark.req("REQ-050")
def test_rejects_mask_with_wrong_shape(scene):
    img, _ = scene
    with pytest.raises(ValueError, match="shape"):
        segment(img, np.ones((10, 10), bool), PARAMS)


@pytest.mark.parametrize("field, value", [
    ("smooth_radius", -1), ("h", 0), ("h", 1), ("dome_fraction", 0),
    ("dome_fraction", 1.5), ("min_area", 0), ("max_diameter", 0),
])
def test_rejects_invalid_params(field, value):
    good = dict(smooth_radius=2, h=0.12, dome_fraction=0.5, min_area=20, max_diameter=40)
    with pytest.raises(ValueError, match=field):
        SegmentParams(**{**good, field: value})


def test_params_load_from_project_config():
    from mammo.config import load_config
    SegmentParams.from_config(load_config())   # no exception
