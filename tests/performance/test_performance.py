"""Performance verification on the test set, at the thresholds frozen in the model metadata."""
import json
from pathlib import Path

import pandas as pd
import pytest

from mammo.evaluate import bootstrap_ci, false_positives_per_image, image_level, metrics_at
from mammo.evidence import attach_table
from mammo.validation import criterion


@pytest.fixture(scope="module")
def region(scored_test, model_under_test, cfg):
    thr = model_under_test.meta["threshold"]
    ev = cfg["evaluation"]
    point = metrics_at(scored_test.target.to_numpy(), scored_test.score.to_numpy(), thr)
    ci = bootstrap_ci(scored_test, "score", thr, ev["bootstrap_reps"], ev["ci_level"], cfg["seed"])
    point["false_positives_per_image"] = false_positives_per_image(scored_test, "score", thr)
    return point, ci


@pytest.fixture(scope="module")
def image(scored_test, model_under_test):
    img = image_level(scored_test, "score")
    return metrics_at(img.target.to_numpy(), img.score.to_numpy(), model_under_test.meta["image_threshold"])


@pytest.fixture(scope="module", autouse=True)
def write_verified_metrics(region, image, cfg, model_under_test):
    """Save what the performance suite measured, for the model card and the regression suite."""
    point, ci = region
    out = Path(cfg["paths"]["report_dir"]) / "verified_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(model=model_under_test.meta["model"], region=point, region_ci=ci,
                                   image=image), indent=2))


def attach_region_evidence(point, ci, model_under_test, scored_test):
    attach_table("Confusion matrix (regions, test set)", pd.DataFrame(
        {"": ["Predicted lesion", "Predicted not lesion"],
         "Actual lesion": [point["tp"], point["fn"]], "Actual not lesion": [point["fp"], point["tn"]]}))
    attach_table("Metrics with 95% CI (resampled by image)", pd.DataFrame(
        [dict(metric=k, value=point[k], ci_low=ci[k][0], ci_high=ci[k][1]) for k in ci]))
    attach_table("Test set and model", pd.DataFrame([dict(
        model=model_under_test.meta["model"], threshold=model_under_test.meta["threshold"],
        images=scored_test.image_id.nunique(), regions=len(scored_test),
        lesion_regions=int(scored_test.target.sum()))]))


@pytest.mark.req("REQ-010")
def test_region_sensitivity(region, check, model_under_test, scored_test):
    """Region sensitivity and its lower 95% bound meet REQ-010 at the frozen threshold."""
    point, ci = region
    attach_region_evidence(point, ci, model_under_test, scored_test)
    check("Region sensitivity", point["sensitivity"], ">=", criterion("REQ-010", "sensitivity_min"))
    check("Region sensitivity, lower 95% bound", ci["sensitivity"][0], ">=",
          criterion("REQ-010", "sensitivity_ci_lower_min"))


@pytest.mark.req("REQ-011")
def test_region_specificity(region, check, model_under_test, scored_test):
    """Region specificity meets REQ-011 at the frozen threshold."""
    point, ci = region
    attach_region_evidence(point, ci, model_under_test, scored_test)
    check("Region specificity", point["specificity"], ">=", criterion("REQ-011", "specificity_min"))


@pytest.mark.req("REQ-012")
def test_region_roc_auc(region, check, model_under_test, scored_test):
    """Region ROC AUC and its lower 95% bound meet REQ-012."""
    point, ci = region
    attach_region_evidence(point, ci, model_under_test, scored_test)
    check("Region ROC AUC", point["roc_auc"], ">=", criterion("REQ-012", "roc_auc_min"))
    check("Region ROC AUC, lower 95% bound", ci["roc_auc"][0], ">=", criterion("REQ-012", "roc_auc_ci_lower_min"))


@pytest.mark.req("REQ-013")
def test_false_positives_per_image(region, check, model_under_test, scored_test):
    """Falsely flagged regions per image stay within REQ-013."""
    point, ci = region
    attach_region_evidence(point, ci, model_under_test, scored_test)
    check("False positives per image", point["false_positives_per_image"], "<=",
          criterion("REQ-013", "false_positives_per_image_max"))


@pytest.mark.req("REQ-014")
@pytest.mark.xfail(strict=True, reason="ANOM-001: image-level specificity far below the clinical requirement")
def test_image_level_specificity_at_screening_sensitivity(image, check, model_under_test):
    """Image-level specificity at the screening threshold meets REQ-014 (known anomaly ANOM-001)."""
    attach_table("Image-level result (test set)", pd.DataFrame([dict(
        image_threshold=model_under_test.meta["image_threshold"], sensitivity=image["sensitivity"],
        specificity=image["specificity"], roc_auc=image["roc_auc"], tp=image["tp"], fp=image["fp"],
        fn=image["fn"], tn=image["tn"])]))
    check.info("Image sensitivity at the image threshold", image["sensitivity"])
    check("Image specificity", image["specificity"], ">=", criterion("REQ-014", "image_specificity_min"))
