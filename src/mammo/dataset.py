"""Build features.csv, images.csv and build_info.json from the DMID images.

Needs data/processed/split.csv. Usage: python -m mammo.dataset
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from mammo.config import load_config
from mammo.data_io import read_image, read_lesion_mask
from mammo.labels import label_candidates, lesion_hits
from mammo.pipeline import align_mask, extract_candidates
from mammo.split import included_images, load_split

ID_COLUMNS = ["image_id", "split", "duplicate_group", "view", "side", "tissue", "image_abnormal"]


def process_one(row: dict, image_path: Path, mask_path: Path | None, cfg: dict) -> tuple[pd.DataFrame, dict]:
    ds = cfg["image"]["downsample"]
    img = read_image(image_path, ds)
    cand = extract_candidates(img, cfg)
    if mask_path is not None:
        lesion = align_mask(read_lesion_mask(mask_path, ds), cand.pre)
        if lesion.shape != img.shape:
            raise ValueError(f"{row['image_id']}: mask {lesion.shape} and image {img.shape} differ")
    else:
        lesion = np.zeros(img.shape, bool)
    feats = label_candidates(cand.features, cand.labels, lesion, cfg["labels"]["min_overlap"])
    hit, total = lesion_hits(cand.labels, lesion, feats.loc[feats.target == 1, "label"].tolist())
    values = {**row, "image_abnormal": row["abnormal"]}
    for pos, col in enumerate(ID_COLUMNS):
        feats.insert(pos, col, values[col])
    summary = dict(height=img.shape[0], width=img.shape[1], flipped=cand.pre.flipped,
                   n_candidates=len(feats), lesions_total=total, lesions_hit=hit)
    return feats, summary


def build(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    images, image_files, mask_files, other_files = included_images(cfg)
    images = images.merge(load_split(cfg), on="image_id", how="left")
    todo = images[images.included]
    if todo.split.isna().any():
        raise ValueError("split.csv does not cover every included image. Re-run: python -m mammo.split")

    results = Parallel(n_jobs=-1)(
        delayed(process_one)(r._asdict(), image_files[r.image_id],
                             mask_files.get(r.image_id) if r.abnormal else None, cfg)
        for r in todo.itertuples(index=False))

    features = pd.concat([f for f, _ in results], ignore_index=True)
    summaries = pd.DataFrame([s for _, s in results], index=todo.image_id)
    images = images.set_index("image_id").join(summaries).reset_index()

    info = {
        "source": "DMID, figshare 10.6084/m9.figshare.24522883 v2, CC BY 4.0",
        "settings": {k: cfg[k] for k in ("image", "labels", "preprocess", "segment", "features")},
        "images_in_metadata": int(len(images)),
        "images_included": int(images.included.sum()),
        "images_excluded": images.loc[~images.included, "exclusion_reason"].value_counts().to_dict(),
        "other_files_in_image_folder": other_files,
        "duplicate_groups_with_copies": int((images.duplicate_group.value_counts() > 1).sum()),
        "image_sizes": images.loc[images.included].groupby(["height", "width"]).size()
                             .rename("n").reset_index().to_dict("records"),
        "regions": int(len(features)),
        "positive_regions": int(features.target.sum()),
        "lesions_total": int(images.lesions_total.fillna(0).sum()),
        "lesions_hit": int(images.lesions_hit.fillna(0).sum()),
    }
    return features, images, info


def main() -> None:
    cfg = load_config()
    features, images, info = build(cfg)
    out = Path(cfg["paths"]["features_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(out, index=False, float_format="%.6g")
    images.to_csv(cfg["paths"]["images_csv"], index=False)
    (out.parent / "build_info.json").write_text(json.dumps(info, indent=2, default=str))
    print(json.dumps({k: v for k, v in info.items() if k not in ("settings", "image_sizes")}, indent=2, default=str))


if __name__ == "__main__":
    main()
