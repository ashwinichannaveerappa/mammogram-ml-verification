"""Drift verification: no false alarm between train and test, and a simulated scanner change is caught."""
import json
from pathlib import Path

import pytest

from mammo.drift import drift_report
from mammo.evidence import attach_table
from mammo.features import FEATURE_NAMES
from mammo.validation import criterion


def simulated_acquisition_shift(df):
    """Brighter images with flatter texture: mean up, contrast down, spread down."""
    out = df.copy()
    out["mean"] = (out["mean"] + 0.05).clip(0, 1)
    out["std"] = out["std"] * 0.85
    for a in (0, 45, 90, 135):
        out[f"contrast_{a}"] = out[f"contrast_{a}"] * 0.7
    return out


@pytest.fixture(scope="module")
def train_test(features):
    return features[features.split == "train"], features[features.split == "test"]


@pytest.mark.req("REQ-040")
def test_no_drift_between_train_and_test(train_test, cfg, check):
    """No feature drifts between training and test images (no false alarm)."""
    train, test = train_test
    threshold = criterion("REQ-040", "psi_drift_threshold")
    report = drift_report(train, test, FEATURE_NAMES, threshold)
    out = Path(cfg["paths"]["report_dir"]) / "drift_train_vs_test.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report.to_dict("records"), indent=2))
    attach_table("PSI and KS per feature: train vs test", report)
    check("Features compared", len(report), "==", len(FEATURE_NAMES))
    check("Largest PSI", float(report.psi.max()), "<", threshold)
    check("Features flagged as drifting", int(report.drift.sum()), "==", 0)


@pytest.mark.req("REQ-040")
def test_simulated_acquisition_shift_is_detected(train_test, check):
    """A simulated scanner change (brighter, flatter images) is flagged as drift."""
    train, test = train_test
    threshold = criterion("REQ-040", "psi_drift_threshold")
    report = drift_report(train, simulated_acquisition_shift(test), FEATURE_NAMES, threshold)
    attach_table("PSI and KS per feature: train vs shifted test", report)
    check("Features flagged as drifting", int(report.drift.sum()), ">=", 1)
    check("PSI of the 'mean' feature", float(report.set_index("feature").loc["mean", "psi"]), ">=", threshold)
