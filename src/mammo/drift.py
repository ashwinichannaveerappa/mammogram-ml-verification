"""Data drift between a reference feature set and a current one.

PSI drives the decision (0.2 or more = drift). The KS test is reported for information only.
"""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

PSI_DRIFT = 0.2
EPS = 1e-6


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0 if np.allclose(current, reference[0]) else float("inf")
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(reference, edges)[0] / len(reference) + EPS
    cur_share = np.histogram(current, edges)[0] / len(current) + EPS
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str],
                 threshold: float = PSI_DRIFT) -> pd.DataFrame:
    rows = []
    for c in columns:
        ks = ks_2samp(reference[c], current[c])
        p = psi(reference[c].to_numpy(), current[c].to_numpy())
        rows.append(dict(feature=c, psi=p, ks_statistic=float(ks.statistic), ks_pvalue=float(ks.pvalue),
                         drift=p >= threshold))
    return pd.DataFrame(rows)
