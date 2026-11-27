"""Train the three models, pick the best on training data, evaluate it once on the test set.

Thresholds and model choice use out-of-fold training scores only.
Usage: python -m mammo.train
"""
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_curve

from mammo.config import PROJECT_ROOT, load_config
from mammo.evaluate import (
    bootstrap_ci,
    false_positives_per_image,
    image_level,
    metrics_at,
    threshold_for_sensitivity,
)
from mammo.features import FEATURE_NAMES
from mammo.models import make_models, scores
from mammo.split import cv_folds

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def load_features(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(cfg["paths"]["features_csv"])
    missing = set(FEATURE_NAMES + ["image_id", "split", "target"]) - set(df.columns)
    if missing:
        raise ValueError(f"Feature table is missing columns: {sorted(missing)}")
    return df[df.split == "train"].reset_index(drop=True), df[df.split == "test"].reset_index(drop=True)


def cross_validate(train: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Out-of-fold scores per model, and per-fold ROC AUC."""
    seed = cfg["seed"]
    folds = cv_folds(train, cfg["split"]["cv_folds"], seed)
    oof = {name: np.zeros(len(train)) for name in make_models(seed)}
    rows = []
    for k, (tr, va) in enumerate(folds):
        for name, model in make_models(seed).items():
            model.fit(train.loc[tr, FEATURE_NAMES], train.loc[tr, "target"])
            s = scores(model, train.loc[va, FEATURE_NAMES])
            oof[name][va] = s
            m = metrics_at(train.loc[va, "target"].to_numpy(), s, np.inf)
            rows.append(dict(model=name, fold=k, roc_auc=m["roc_auc"], average_precision=m["average_precision"]))
    return pd.DataFrame(rows), oof


def main() -> None:
    cfg = load_config()
    seed, ev = cfg["seed"], cfg["evaluation"]
    target_sens = cfg["training"]["target_sensitivity"]
    train, test = load_features(cfg)
    print(f"Train: {len(train)} regions from {train.image_id.nunique()} images, {int(train.target.sum())} lesions")
    print(f"Test:  {len(test)} regions from {test.image_id.nunique()} images, {int(test.target.sum())} lesions")

    cv, oof = cross_validate(train, cfg)
    cv_summary = cv.groupby("model")[["roc_auc", "average_precision"]].agg(["mean", "std"])
    print("\nCross-validation on training images:\n" + cv_summary.round(3).to_string())

    thresholds = {n: threshold_for_sensitivity(train.target.to_numpy(), s, target_sens) for n, s in oof.items()}
    image_thresholds = {}
    for n, s in oof.items():
        img = image_level(train.assign(oof=s), "oof")
        image_thresholds[n] = threshold_for_sensitivity(img.target.to_numpy(), img.oof.to_numpy(), target_sens)
    best = cv_summary[("roc_auc", "mean")].idxmax()
    print(f"\nChosen model (highest mean CV ROC AUC): {best}")

    results, fitted = {}, {}
    test_scored = test.copy()
    for name, model in make_models(seed).items():
        model.fit(train[FEATURE_NAMES], train.target)
        fitted[name] = model
        col = f"score_{name}"
        test_scored[col] = scores(model, test[FEATURE_NAMES])
        thr = thresholds[name]
        region = metrics_at(test.target.to_numpy(), test_scored[col].to_numpy(), thr)
        region_ci = bootstrap_ci(test_scored, col, thr, ev["bootstrap_reps"], ev["ci_level"], seed)
        img = image_level(test_scored, col)
        ithr = image_thresholds[name]
        image = metrics_at(img.target.to_numpy(), img[col].to_numpy(), ithr)
        image_ci = bootstrap_ci(img, col, ithr, ev["bootstrap_reps"], ev["ci_level"], seed)
        region["false_positives_per_image"] = false_positives_per_image(test_scored, col, thr)
        results[name] = dict(threshold=thr, image_threshold=ithr,
                             cv_roc_auc_mean=float(cv_summary.loc[name, ("roc_auc", "mean")]),
                             cv_roc_auc_std=float(cv_summary.loc[name, ("roc_auc", "std")]),
                             region=region, region_ci=region_ci, image=image, image_ci=image_ci)

    report_dir, model_dir = Path(cfg["paths"]["report_dir"]), Path(cfg["paths"]["model_dir"])
    (report_dir / "figures").mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    metrics = dict(chosen_model=best, target_sensitivity=target_sens, ci_level=ev["ci_level"],
                   bootstrap_reps=ev["bootstrap_reps"],
                   test_set=dict(regions=len(test), lesion_regions=int(test.target.sum()),
                                 images=int(test.image_id.nunique()),
                                 images_with_lesion=int(test.groupby("image_id").target.max().sum())),
                   models=results)
    (report_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    cv.to_csv(report_dir / "cv_results.csv", index=False)

    fig, ax = plt.subplots(figsize=(5, 5))
    for name in results:
        fpr, tpr, _ = roc_curve(test.target, test_scored[f"score_{name}"])
        ax.plot(fpr, tpr, label=f"{name} (AUC {results[name]['region']['roc_auc']:.2f})")
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Region-level ROC, held-out test images")
    ax.legend(loc="lower right")
    fig.savefig(report_dir / "figures" / "roc_test.png", dpi=120, bbox_inches="tight")

    joblib.dump(fitted[best], model_dir / "best_model.joblib")
    meta = dict(model=best, threshold=thresholds[best], image_threshold=image_thresholds[best],
                feature_names=FEATURE_NAMES, seed=seed,
                trained_on=dict(regions=len(train), images=int(train.image_id.nunique())),
                features_csv_sha256=sha256(cfg["paths"]["features_csv"]),
                model_sha256=sha256(model_dir / "best_model.joblib"),
                git_commit=git_commit(), python=platform.python_version(),
                sklearn=sklearn.__version__, numpy=np.__version__)
    (model_dir / "metadata.json").write_text(json.dumps(meta, indent=2))

    r = results[best]
    fmt = lambda m, k: f"{r[m][k]:.3f} [{r[m + '_ci'][k][0]:.3f}, {r[m + '_ci'][k][1]:.3f}]"  # noqa: E731
    print(f"\nTest set, {best}, region threshold {r['threshold']:.4g}, image threshold {r['image_threshold']:.4g}:")
    for k in ("sensitivity", "specificity", "precision", "roc_auc"):
        print(f"  region {k:<12} {fmt('region', k)}")
    print(f"  region false positives per image {r['region']['false_positives_per_image']:.1f}")
    for k in ("sensitivity", "specificity", "roc_auc"):
        print(f"  image  {k:<12} {fmt('image', k)}")


if __name__ == "__main__":
    main()
