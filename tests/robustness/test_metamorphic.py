"""Metamorphic robustness: a small change to the image must not change the decision.

Needs the DMID images; skips without them.
"""
import numpy as np
import pandas as pd
import pytest
from joblib import Parallel, delayed

from mammo.data_io import read_image
from mammo.evidence import attach_table
from mammo.pipeline import extract_candidates
from mammo.validation import add_noise, criterion, scale_contrast, shift_brightness

N_IMAGES = 30


@pytest.fixture(scope="module")
def test_images(raw_images_dir, images, cfg):
    ids = images[images.included & (images.split == "test")].sample(N_IMAGES, random_state=cfg["seed"]).image_id
    ds = cfg["image"]["downsample"]
    return {i: read_image(raw_images_dir / f"{i}.tif", ds) for i in ids}


def _image_score(img, cfg, model):
    return model.image_score(extract_candidates(img, cfg).features)


def scores_for(imgs: dict, transform, cfg, model) -> np.ndarray:
    return np.array(Parallel(n_jobs=-1)(delayed(_image_score)(transform(i, img), cfg, model)
                                        for i, img in imgs.items()))


@pytest.fixture(scope="module")
def baseline(test_images, cfg, model_under_test):
    return scores_for(test_images, lambda _, img: img, cfg, model_under_test)


def compare(name, test_images, base, changed, threshold, check, req, key="decision_agreement_min"):
    """Attach a per-image table and check decision agreement."""
    flagged_before, flagged_after = base >= threshold, changed >= threshold
    table = pd.DataFrame({"image_id": list(test_images), "score_original": base, f"score_{name}": changed,
                          "abs_change": np.abs(changed - base),
                          "flagged_original": flagged_before, f"flagged_{name}": flagged_after,
                          "decision_changed": flagged_before != flagged_after})
    attach_table(f"Per-image scores: original vs {name} (threshold {threshold:.4g})", table)
    agree = float(np.mean(flagged_before == flagged_after))
    check("Images tested", len(table), "==", N_IMAGES)
    check.info(f"Images whose decision changed ({name})", int(table.decision_changed.sum()))
    check(f"Decision agreement ({name})", agree, ">=", criterion(req, key))
    return table


@pytest.mark.req("REQ-020")
def test_mirrored_image_gives_same_score(test_images, baseline, cfg, model_under_test, check):
    """Mirroring an image left-right must not change its score at all."""
    mirrored = scores_for(test_images, lambda _, img: np.fliplr(img), cfg, model_under_test)
    attach_table("Per-image scores: original vs mirrored", pd.DataFrame(
        {"image_id": list(test_images), "score_original": baseline, "score_mirrored": mirrored,
         "abs_difference": np.abs(mirrored - baseline)}), float_format="{:.6g}")
    check("Images tested", len(mirrored), "==", N_IMAGES)
    check("Largest score difference", float(np.max(np.abs(mirrored - baseline))), "<=",
          criterion("REQ-020", "score_abs_difference_max"))


@pytest.mark.req("REQ-021")
def test_decision_stable_under_noise(test_images, baseline, cfg, model_under_test, check):
    """Gaussian sensor noise must not change the image-level decision for more than 10% of images."""
    sigma = criterion("REQ-021", "noise_sigma")
    ids = list(test_images)
    noisy = scores_for(test_images, lambda i, img: add_noise(img, sigma, seed=ids.index(i)), cfg, model_under_test)
    compare(f"noise sigma {sigma}", test_images, baseline, noisy, model_under_test.meta["image_threshold"],
            check, "REQ-021")


@pytest.mark.req("REQ-022")
@pytest.mark.parametrize("sign", [+1, -1], ids=["brighter", "darker"])
def test_decision_stable_under_brightness_shift(test_images, baseline, cfg, model_under_test, check, sign):
    """A brightness shift of 0.03 must not change the decision for more than 10% of images."""
    delta = sign * criterion("REQ-022", "brightness_shift")
    shifted = scores_for(test_images, lambda _, img: shift_brightness(img, delta), cfg, model_under_test)
    compare(f"brightness {delta:+.2f}", test_images, baseline, shifted, model_under_test.meta["image_threshold"],
            check, "REQ-022")


@pytest.mark.req("REQ-023")
@pytest.mark.parametrize("factor", [0.95, 1.05])
def test_decision_stable_under_contrast_change(test_images, baseline, cfg, model_under_test, check, factor):
    """Scaling contrast by 5% must not change the decision for more than 10% of images."""
    check("Contrast factor is one the requirement names", factor, "in", criterion("REQ-023", "contrast_factors"))
    changed = scores_for(test_images, lambda _, img: scale_contrast(img, factor), cfg, model_under_test)
    compare(f"contrast x{factor}", test_images, baseline, changed, model_under_test.meta["image_threshold"],
            check, "REQ-023")
