"""Unit tests for region labelling and lesion hit counting."""
import numpy as np
import pandas as pd
import pytest

from mammo.labels import label_candidates, lesion_hits


def scene():
    labels = np.zeros((20, 20), int)
    labels[2:6, 2:6] = 1        # fully inside the lesion
    labels[8:12, 2:6] = 2       # half inside
    labels[14:18, 14:18] = 3    # outside
    lesion = np.zeros((20, 20), bool)
    lesion[0:10, 0:8] = True
    return labels, lesion


@pytest.mark.req("REQ-003")
def test_overlap_and_target():
    labels, lesion = scene()
    df = label_candidates(pd.DataFrame({"label": [1, 2, 3]}), labels, lesion, 0.5)
    assert df.overlap.tolist() == pytest.approx([1.0, 0.5, 0.0])
    assert df.target.tolist() == [1, 1, 0]
    df = label_candidates(pd.DataFrame({"label": [1, 2, 3]}), labels, lesion, 0.75)
    assert df.target.tolist() == [1, 0, 0]


def test_empty_candidates():
    labels, lesion = scene()
    df = label_candidates(pd.DataFrame({"label": pd.Series(dtype=int)}), labels, lesion, 0.5)
    assert df.empty and {"overlap", "target"} <= set(df.columns)


def test_rejects_shape_mismatch():
    labels, _ = scene()
    with pytest.raises(ValueError, match="shape"):
        label_candidates(pd.DataFrame({"label": [1]}), labels, np.zeros((5, 5), bool), 0.5)


def test_lesion_hits_counts_each_lesion_once():
    labels, lesion = scene()
    lesion[15:19, 15:19] = True                 # a second lesion under region 3
    assert lesion_hits(labels, lesion, [1, 2]) == (1, 2)
    assert lesion_hits(labels, lesion, [1, 2, 3]) == (2, 2)
    assert lesion_hits(labels, np.zeros_like(lesion), [1]) == (0, 0)
