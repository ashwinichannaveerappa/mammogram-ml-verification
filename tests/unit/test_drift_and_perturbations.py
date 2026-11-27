"""Unit tests for the drift statistics and the metamorphic perturbations."""
import numpy as np
import pandas as pd
import pytest

from mammo.drift import drift_report, psi
from mammo.validation import add_noise, scale_contrast, shift_brightness


@pytest.mark.req("REQ-040")
def test_psi_zero_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=5000)
    assert psi(ref, rng.normal(size=5000)) < 0.05
    assert psi(ref, rng.normal(loc=1.0, size=5000)) > 0.2


def test_psi_constant_reference():
    assert psi(np.ones(10), np.ones(5)) == 0.0
    assert psi(np.ones(10), np.zeros(5)) == float("inf")


@pytest.mark.req("REQ-040")
def test_drift_report_flags_only_shifted_column():
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"a": rng.normal(size=3000), "b": rng.normal(size=3000)})
    cur = pd.DataFrame({"a": rng.normal(size=3000), "b": rng.normal(loc=1, size=3000)})
    report = drift_report(ref, cur, ["a", "b"]).set_index("feature")
    assert not report.loc["a", "drift"] and report.loc["b", "drift"]


@pytest.fixture
def img():
    out = np.zeros((40, 40))
    out[:, :20] = np.linspace(0.2, 0.8, 20)
    return out


@pytest.mark.parametrize("transform", [
    lambda i: add_noise(i, 0.05, seed=0), lambda i: shift_brightness(i, 0.3),
    lambda i: shift_brightness(i, -0.3), lambda i: scale_contrast(i, 2.0),
])
def test_perturbations_keep_valid_range_and_black_background(img, transform):
    out = transform(img)
    assert out.shape == img.shape and out.min() >= 0 and out.max() <= 1
    assert np.all(out[:, 20:] == 0)


def test_perturbations_do_what_they_say(img):
    breast = img > 0
    assert shift_brightness(img, 0.1)[breast].mean() > img[breast].mean()
    assert scale_contrast(img, 1.5)[breast].std() > img[breast].std()
    assert not np.array_equal(add_noise(img, 0.01, seed=0), img)
    np.testing.assert_array_equal(add_noise(img, 0.01, seed=3), add_noise(img, 0.01, seed=3))


def test_checker_records_expected_actual_and_fails_loudly():
    from mammo.evidence import Checker
    c = Checker()
    c("Sensitivity", 0.8, ">=", 0.75)
    c.info("Images", 30)
    with pytest.raises(AssertionError, match="expected >= 0.9, actual 0.8 -> FAIL"):
        c("Agreement", 0.8, ">=", 0.9)
    assert [(x.expected, x.actual, x.passed) for x in c.checks] == [
        (">= 0.75", "0.8", True), ("context only", "30", True), (">= 0.9", "0.8", False)]
    assert "FAIL" in c.table_html() and "INFO" in c.table_html()
