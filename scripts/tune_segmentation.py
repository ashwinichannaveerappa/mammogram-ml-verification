"""Tune segmentation on training images.

Rule: among settings with lesion recall >= MIN_RECALL, pick the fewest candidates per image.
Usage: PYTHONPATH=src python scripts/tune_segmentation.py
"""
import itertools
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

from mammo.config import load_config
from mammo.data_io import read_image, read_lesion_mask
from mammo.labels import label_candidates, lesion_hits
from mammo.pipeline import align_mask
from mammo.preprocess import preprocess
from mammo.segment import SegmentParams, segment
from mammo.split import included_images, load_split

MIN_RECALL = 0.85
GRID = {
    "smooth_radius": [2, 4],
    "h": [0.08, 0.12, 0.16, 0.20, 0.25],
    "dome_fraction": [0.5, 0.7],
    "min_area": [30, 80],
    "max_diameter": [200],
}


def load_one(image_id, image_path, mask_path, cfg):
    ds = cfg["image"]["downsample"]
    pre = preprocess(read_image(image_path, ds), cfg)
    lesion = align_mask(read_lesion_mask(mask_path, ds), pre) if mask_path else None
    return image_id, pre, lesion


def score(params: SegmentParams, cached, min_overlap) -> dict:
    hit = total = cands = pos = 0
    for _, pre, lesion in cached:
        labels = segment(pre.image, pre.mask, params)
        n = int(labels.max())
        cands += n
        if lesion is not None:
            import pandas as pd_  # local alias keeps worker pickling simple
            df = label_candidates(pd_.DataFrame({"label": range(1, n + 1)}), labels, lesion, min_overlap)
            pos_labels = df.loc[df.target == 1, "label"].tolist()
            pos += len(pos_labels)
            h, t = lesion_hits(labels, lesion, pos_labels)
            hit, total = hit + h, total + t
    return dict(**params.__dict__, lesion_recall=hit / max(total, 1), lesions=total,
                candidates_per_image=cands / len(cached), positive_fraction=pos / max(cands, 1))


def main() -> None:
    cfg = load_config()
    images, image_files, mask_files, _ = included_images(cfg)
    images = images.merge(load_split(cfg), on="image_id")
    train = images[images.included & (images.split == "train")]
    sample = pd.concat([train[train.abnormal].sample(100, random_state=cfg["seed"]),
                        train[~train.abnormal].sample(30, random_state=cfg["seed"])])
    print(f"Tuning on {len(sample)} training images ({int(sample.abnormal.sum())} with lesions)")

    cached = Parallel(n_jobs=-1)(
        delayed(load_one)(r.image_id, image_files[r.image_id], mask_files.get(r.image_id) if r.abnormal else None, cfg)
        for r in sample.itertuples())

    combos = [dict(zip(GRID, v, strict=True)) for v in itertools.product(*GRID.values())]
    rows = Parallel(n_jobs=-1)(
        delayed(score)(SegmentParams(**c), cached, cfg["labels"]["min_overlap"]) for c in combos)
    table = pd.DataFrame(rows).sort_values(["lesion_recall", "candidates_per_image"], ascending=[False, True])
    out = Path(cfg["paths"]["report_dir"]) / "segmentation_tuning.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False, float_format="%.4f")
    print(table.head(15).to_string(index=False))
    ok = table[table.lesion_recall >= MIN_RECALL].sort_values("candidates_per_image")
    print("\nChosen:" if len(ok) else "\nNo setting reaches the recall target. Best recall:")
    print((ok if len(ok) else table).head(1).to_string(index=False))


if __name__ == "__main__":
    main()
