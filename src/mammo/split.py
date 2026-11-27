"""Train/test split and cross-validation folds, grouped by duplicate group.

DMID has no patient ids, so views of the same woman may be split (RISK-005).
Usage: python -m mammo.split
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold

from mammo.config import load_config
from mammo.data_io import image_table, list_image_files, read_image, read_metadata
from mammo.duplicates import duplicate_groups, near_duplicate_pairs, thumbnail

DUPLICATE_THRESHOLD = 0.99


def assign_holdout(images: pd.DataFrame, groups: pd.Series, test_size: float, seed: int) -> pd.Series:
    """'train' or 'test' per image. Groups never straddle the split; strata = abnormal x severity."""
    n_splits = round(1 / test_size)
    labels = images.abnormal.astype(str) + "_" + images.severity.fillna("none").astype(str)
    strata = labels.astype("category").cat.codes
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    _, test_idx = next(cv.split(images, strata, groups=groups))
    split = pd.Series("train", index=images.index)
    split.iloc[test_idx] = "test"
    return split


def cv_folds(regions: pd.DataFrame, n_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stratified folds over regions, grouped by duplicate group so no image is split across folds."""
    groups = regions["duplicate_group"] if "duplicate_group" in regions else regions["image_id"]
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(cv.split(regions, regions.target, groups=groups))


def included_images(cfg: dict) -> tuple[pd.DataFrame, dict[str, Path], dict[str, Path], list[str]]:
    """Image table with inclusion decisions, plus the image and mask file maps."""
    raw = Path(cfg["paths"]["raw_dir"])
    d = cfg["dmid"]
    images = image_table(read_metadata(raw / d["metadata"]))
    image_files, other_files = list_image_files(raw / d["images_dir"])
    mask_files, _ = list_image_files(raw / d["masks_dir"])

    def reason(r):
        if r.image_id not in image_files:
            return "image file missing"
        if r.abnormal and r.image_id not in mask_files:
            return "abnormal but no lesion mask"
        return ""

    images["exclusion_reason"] = [reason(r) for r in images.itertuples()]
    images["included"] = images.exclusion_reason == ""
    return images, image_files, mask_files, other_files


def _thumb(path: Path, downsample: int) -> np.ndarray:
    return thumbnail(read_image(path, downsample))


def compute_split(cfg: dict) -> tuple[pd.DataFrame, list[tuple[str, str, float]]]:
    images, image_files, _, _ = included_images(cfg)
    inc = images[images.included].reset_index(drop=True)
    thumbs = Parallel(n_jobs=-1)(delayed(_thumb)(image_files[i], cfg["image"]["downsample"]) for i in inc.image_id)
    pairs = near_duplicate_pairs(dict(zip(inc.image_id, thumbs, strict=True)), DUPLICATE_THRESHOLD)
    groups = duplicate_groups(list(inc.image_id), pairs)
    inc["duplicate_group"] = inc.image_id.map(groups)
    inc["split"] = assign_holdout(inc, inc.duplicate_group, cfg["split"]["test_size"], cfg["seed"])
    return inc[["image_id", "duplicate_group", "split"]], pairs


def load_split(cfg: dict) -> pd.DataFrame:
    path = Path(cfg["paths"]["split_csv"])
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m mammo.split")
    return pd.read_csv(path)


def main() -> None:
    cfg = load_config()
    split, pairs = compute_split(cfg)
    out = Path(cfg["paths"]["split_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(out, index=False)
    (out.parent / "duplicates.json").write_text(json.dumps(
        [dict(a=a, b=b, correlation=round(c, 5)) for a, b, c in pairs], indent=2))
    print(split.split.value_counts().to_string())
    print(f"Near-duplicate pairs (correlation >= {DUPLICATE_THRESHOLD}): {pairs}")


if __name__ == "__main__":
    main()
