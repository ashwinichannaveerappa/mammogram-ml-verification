"""Metrics, operating threshold and bootstrap confidence intervals.

Intervals resample whole images, because regions from one image are correlated.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

METRICS = ("sensitivity", "specificity", "precision", "roc_auc", "average_precision")


def confusion(y: np.ndarray, pred: np.ndarray) -> dict:
    y, pred = np.asarray(y).astype(bool), np.asarray(pred).astype(bool)
    return dict(tp=int((y & pred).sum()), fp=int((~y & pred).sum()),
                fn=int((y & ~pred).sum()), tn=int((~y & ~pred).sum()))


def metrics_at(y: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    """Sensitivity, specificity, precision at a threshold, plus AUCs. Undefined metrics are NaN."""
    y = np.asarray(y).astype(int)
    c = confusion(y, score >= threshold)
    div = lambda a, b: a / b if b else float("nan")  # noqa: E731
    both = len(np.unique(y)) == 2
    return dict(
        **c,
        sensitivity=div(c["tp"], c["tp"] + c["fn"]),
        specificity=div(c["tn"], c["tn"] + c["fp"]),
        precision=div(c["tp"], c["tp"] + c["fp"]),
        roc_auc=float(roc_auc_score(y, score)) if both else float("nan"),
        average_precision=float(average_precision_score(y, score)) if both else float("nan"),
    )


def threshold_for_sensitivity(y: np.ndarray, score: np.ndarray, target: float) -> float:
    """Highest threshold whose sensitivity is at least `target`."""
    y = np.asarray(y).astype(bool)
    if not y.any():
        raise ValueError("No positive cases: cannot set a sensitivity-based threshold")
    pos = np.sort(score[y])[::-1]
    k = int(np.ceil(target * len(pos)))          # need at least k positives at or above the threshold
    return float(pos[k - 1])


def bootstrap_ci(df: pd.DataFrame, score_col: str, threshold: float, reps: int, level: float,
                 seed: int, group_col: str = "image_id", target_col: str = "target") -> dict:
    """Percentile CIs for every metric in METRICS, resampling groups (images) with replacement."""
    rng = np.random.default_rng(seed)
    groups = [g for _, g in df.groupby(group_col, sort=True)]
    ys = [g[target_col].to_numpy() for g in groups]
    ss = [g[score_col].to_numpy() for g in groups]
    samples = {m: [] for m in METRICS}
    for _ in range(reps):
        idx = rng.integers(0, len(groups), len(groups))
        y = np.concatenate([ys[i] for i in idx])
        s = np.concatenate([ss[i] for i in idx])
        m = metrics_at(y, s, threshold)
        for k in METRICS:
            samples[k].append(m[k])
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    return {k: [float(np.nanpercentile(v, lo)), float(np.nanpercentile(v, hi))] for k, v in samples.items()}


def image_level(df: pd.DataFrame, score_col: str) -> pd.DataFrame:
    """One row per image: target = marked abnormal in the metadata, score = highest region score.

    Using the metadata means a lesion missed by segmentation still counts as a missed image.
    """
    g = df.groupby("image_id")
    return pd.DataFrame({"target": g["image_abnormal"].max().astype(int), score_col: g[score_col].max()}).reset_index()


def false_positives_per_image(df: pd.DataFrame, score_col: str, threshold: float) -> float:
    """Average number of flagged non-lesion regions per image: what a reader would have to dismiss."""
    fp = ((df[score_col] >= threshold) & (df["target"] == 0)).sum()
    return float(fp / df["image_id"].nunique())
