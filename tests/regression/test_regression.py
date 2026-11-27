"""Regression verification: metrics against the approved baseline (REQ-030), and exact reproducibility (REQ-031)."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from mammo.evaluate import metrics_at
from mammo.evidence import attach_table
from mammo.features import FEATURE_NAMES
from mammo.models import make_models, scores
from mammo.validation import BASELINE_FILE, criterion

COMPARED = ("sensitivity", "specificity", "roc_auc", "average_precision")


@pytest.fixture(scope="module")
def baseline():
    if not BASELINE_FILE.exists():
        pytest.fail(f"No approved baseline at {BASELINE_FILE}. Run: make baseline, then review the diff")
    return json.loads(BASELINE_FILE.read_text())


@pytest.mark.req("REQ-030")
def test_same_model_type_as_baseline(baseline, model_under_test, check):
    """The chosen model type is the one the baseline was approved for."""
    check("Chosen model type", model_under_test.meta["model"], "==", baseline["model"])


@pytest.mark.req("REQ-030")
@pytest.mark.parametrize("metric", COMPARED)
def test_metric_not_worse_than_baseline(baseline, scored_test, model_under_test, metric, check):
    """A test-set metric is not worse than the approved baseline minus the tolerance."""
    now = metrics_at(scored_test.target.to_numpy(), scored_test.score.to_numpy(), model_under_test.meta["threshold"])
    tol = criterion("REQ-030", "tolerance")
    attach_table("Baseline vs now", pd.DataFrame(
        [dict(metric=m, baseline=baseline["region"][m], now=now[m], change=now[m] - baseline["region"][m])
         for m in COMPARED]))
    check(f"{metric} now (baseline {baseline['region'][metric]:.4f}, tolerance {tol})",
          now[metric], ">=", round(baseline["region"][metric] - tol, 4))


@pytest.mark.req("REQ-031")
def test_model_was_trained_on_current_feature_table(cfg, model_under_test, check):
    """The saved model records the hash of the feature table it was trained on, and it matches today's table."""
    digest = hashlib.sha256(open(cfg["paths"]["features_csv"], "rb").read()).hexdigest()
    check("Feature table SHA-256", digest[:16], "==", model_under_test.meta["features_csv_sha256"][:16])


@pytest.mark.req("REQ-031")
def test_retraining_gives_identical_predictions(features, scored_test, model_under_test, cfg, check):
    """Retraining with the same data, code and seed reproduces the saved model's predictions exactly."""
    train = features[features.split == "train"]
    fresh = make_models(cfg["seed"])[model_under_test.meta["model"]]
    fresh.fit(train[FEATURE_NAMES], train.target)
    diff = np.abs(scores(fresh, scored_test[FEATURE_NAMES]) - scored_test.score.to_numpy())
    check("Test regions compared", len(diff), "==", len(scored_test))
    check("Largest prediction difference", float(diff.max()), "<=",
          criterion("REQ-031", "prediction_abs_difference_max"))
