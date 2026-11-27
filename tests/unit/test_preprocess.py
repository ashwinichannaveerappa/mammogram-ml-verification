"""Preprocessing tests on small synthetic images with known answers."""
import numpy as np
import pytest

from mammo.preprocess import (
    auto_flip,
    breast_mask,
    breast_side,
    enhance_contrast,
    preprocess,
    remove_background,
    validate_image,
)

SIZE = 256
THRESHOLD = 0.07
CFG = {"preprocess": {"background_threshold": THRESHOLD,
                      "clahe_clip_limit": 0.01,
                      "clahe_kernel_size": 32}}

# Known positions in the synthetic image (row, col slices).
LABEL = (slice(10, 20), slice(220, 240))      # bright film label, top right, not touching the breast
HOLE = (slice(120, 136), slice(40, 56))       # dark fatty area inside the breast
BLOB_CENTRE = (128, 60)


@pytest.fixture
def mammogram() -> np.ndarray:
    """256 x 256 synthetic mammogram: breast on the left, a mass, a fatty patch and a film label."""
    rng = np.random.default_rng(0)
    rows, cols = np.mgrid[:SIZE, :SIZE]
    img = np.zeros((SIZE, SIZE))
    breast = (rows - SIZE // 2) ** 2 + cols ** 2 < 110 ** 2
    img[breast] = 0.35 + 0.05 * rng.standard_normal(breast.sum())
    blob = (rows - BLOB_CENTRE[0]) ** 2 + (cols - BLOB_CENTRE[1]) ** 2 < 8 ** 2
    img[blob] = 0.8
    img[HOLE] = 0.02
    img[LABEL] = 0.9
    return np.clip(img, 0, 1)



@pytest.mark.req("REQ-050")
@pytest.mark.parametrize("bad, message", [
    (np.zeros((4, 4, 3)), "2D"),
    (np.zeros((0, 0)), "empty"),
    (np.zeros((4, 4), dtype=np.uint8), "float"),
    (np.full((4, 4), np.nan), "NaN"),
    (np.full((4, 4), 1.5), r"\[0, 1\]"),
    (np.full((4, 4), -0.1), r"\[0, 1\]"),
    ([[0.1, 0.2]], "numpy"),
])
def test_validate_image_rejects_bad_input(bad, message):
    with pytest.raises(ValueError, match=message):
        validate_image(bad)


def test_validate_image_accepts_valid(mammogram):
    validate_image(mammogram)   # no exception



def test_breast_side_detects_left(mammogram):
    assert breast_side(mammogram) == "left"


def test_breast_side_detects_right(mammogram):
    assert breast_side(np.fliplr(mammogram)) == "right"


def test_auto_flip_leaves_left_facing_image_unchanged(mammogram):
    out, flipped = auto_flip(mammogram)
    assert not flipped
    np.testing.assert_array_equal(out, mammogram)


@pytest.mark.req("REQ-020")
def test_auto_flip_mirrors_right_facing_image(mammogram):
    out, flipped = auto_flip(np.fliplr(mammogram))
    assert flipped
    np.testing.assert_array_equal(out, mammogram)


def test_auto_flip_is_idempotent(mammogram):
    once, _ = auto_flip(np.fliplr(mammogram))
    twice, flipped_again = auto_flip(once)
    assert not flipped_again
    np.testing.assert_array_equal(once, twice)


def test_auto_flip_does_not_modify_input(mammogram):
    right = np.fliplr(mammogram).copy()
    before = right.copy()
    auto_flip(right)
    np.testing.assert_array_equal(right, before)



def test_mask_removes_label_artefact(mammogram):
    mask = breast_mask(mammogram, THRESHOLD)
    assert not mask[LABEL].any()


def test_mask_keeps_breast_and_mass(mammogram):
    mask = breast_mask(mammogram, THRESHOLD)
    assert mask[BLOB_CENTRE]
    assert mask[SIZE // 2, 5]        # near the chest wall


def test_mask_fills_dark_hole_inside_breast(mammogram):
    mask = breast_mask(mammogram, THRESHOLD)
    assert mask[HOLE].all()


def test_mask_is_one_connected_region(mammogram):
    from skimage import measure
    assert measure.label(breast_mask(mammogram, THRESHOLD)).max() == 1


@pytest.mark.req("REQ-050")
def test_mask_rejects_black_image():
    with pytest.raises(ValueError, match="black"):
        breast_mask(np.zeros((32, 32)), THRESHOLD)


@pytest.mark.parametrize("threshold", [0, 1, -0.1, 1.5])
def test_mask_rejects_bad_threshold(mammogram, threshold):
    with pytest.raises(ValueError, match="threshold"):
        breast_mask(mammogram, threshold)


def test_remove_background_zeroes_outside_and_keeps_inside(mammogram):
    out, mask = remove_background(mammogram, THRESHOLD)
    assert np.all(out[~mask] == 0)
    np.testing.assert_array_equal(out[mask], mammogram[mask])



def test_clahe_output_shape_and_range(mammogram):
    out = enhance_contrast(mammogram, 0.01, 32)
    assert out.shape == mammogram.shape
    assert out.dtype == np.float64
    assert out.min() >= 0 and out.max() <= 1


def test_clahe_increases_local_contrast():
    """A flat, low-contrast patch should have a wider spread after CLAHE."""
    rng = np.random.default_rng(1)
    flat = np.clip(0.30 + 0.02 * rng.standard_normal((128, 128)), 0, 1)
    out = enhance_contrast(flat, 0.01, 32)
    assert out.std() > 2 * flat.std()


def test_clahe_keeps_background_black_with_mask(mammogram):
    clean, mask = remove_background(mammogram, THRESHOLD)
    out = enhance_contrast(clean, 0.01, 32, mask)
    assert np.all(out[~mask] == 0)


def test_clahe_is_deterministic(mammogram):
    a = enhance_contrast(mammogram, 0.01, 32)
    b = enhance_contrast(mammogram, 0.01, 32)
    np.testing.assert_array_equal(a, b)


def test_clahe_rejects_mismatched_mask(mammogram):
    with pytest.raises(ValueError, match="shape"):
        enhance_contrast(mammogram, 0.01, 32, np.ones((10, 10), bool))



def test_preprocess_right_facing_image(mammogram):
    result = preprocess(np.fliplr(mammogram), CFG)
    assert result.flipped
    assert result.image.shape == mammogram.shape
    assert result.mask[BLOB_CENTRE]                 # mass is back on the left side
    assert np.all(result.image[~result.mask] == 0)
    assert not result.mask[LABEL].any()


@pytest.mark.req("REQ-020")
def test_preprocess_same_result_for_either_orientation(mammogram):
    """Flipping the input must not change the final output: it is undone by auto_flip."""
    a = preprocess(mammogram, CFG)
    b = preprocess(np.fliplr(mammogram), CFG)
    np.testing.assert_allclose(a.image, b.image)
    np.testing.assert_array_equal(a.mask, b.mask)


def test_preprocess_with_project_config(mammogram):
    """The real config file must load and work with the chain."""
    from mammo.config import load_config
    cfg = load_config()
    result = preprocess(mammogram, cfg)
    assert result.image.min() >= 0 and result.image.max() <= 1
