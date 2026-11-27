"""Data verification: split separation, duplicates, labels, balance, input format, features."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mammo.data_io import LESION_CODES, list_image_files, read_metadata
from mammo.evidence import attach_json, attach_table
from mammo.features import FEATURE_NAMES
from mammo.validation import criterion


@pytest.mark.req("REQ-001")
def test_no_image_in_both_train_and_test(features, check):
    """No image has candidate regions in both the training and the test set."""
    per_image = features.groupby("image_id").split.nunique()
    shared = per_image[per_image > 1].index.tolist()
    check("Images checked", len(per_image), ">", 0)
    check("Images in both train and test", len(shared), "<=", criterion("REQ-001", "shared_images_max"),
          detail=f"Shared: {shared}")


@pytest.mark.req("REQ-001")
def test_no_duplicate_group_in_both_train_and_test(images, check):
    """No group of near-duplicate images is split between training and test."""
    inc = images[images.included]
    per_group = inc.groupby("duplicate_group").split.nunique()
    shared = per_group[per_group > 1].index.tolist()
    check("Duplicate groups checked", len(per_group), ">", 0)
    check("Groups split across train and test", len(shared), "<=",
          criterion("REQ-001", "shared_duplicate_groups_max"), detail=f"Split groups: {shared}")


@pytest.mark.req("REQ-001")
def test_feature_table_split_matches_image_table(features, images, check):
    """Every image has the same split in the feature table and in the image table."""
    a = features.drop_duplicates("image_id").set_index("image_id").split
    b = images.set_index("image_id").split.reindex(a.index)
    check("Images with a different split in the two tables", int((a != b).sum()), "==", 0)



@pytest.mark.req("REQ-002")
def test_known_duplicate_pairs_are_grouped(cfg, images, check):
    """Every near-duplicate pair found by pixel content is in the same duplicate group."""
    pairs = json.loads((Path(cfg["paths"]["features_csv"]).parent / "duplicates.json").read_text())
    group = images.set_index("image_id").duplicate_group
    split = images.set_index("image_id").split
    table = pd.DataFrame([dict(a=p["a"], b=p["b"], correlation=p["correlation"],
                               same_group=group[p["a"]] == group[p["b"]],
                               split_a=split[p["a"]], split_b=split[p["b"]]) for p in pairs])
    attach_table("Near-duplicate pairs", table)
    check("Near-duplicate pairs found", len(pairs), ">", 0)
    check("Lowest correlation among pairs", float(table.correlation.min()), ">=",
          criterion("REQ-002", "duplicate_correlation_threshold"))
    check("Pairs not in the same group", int((~table.same_group).sum()), "==", 0)


@pytest.mark.req("REQ-002")
def test_no_duplicate_rows_in_feature_table(features, check):
    """The feature table has no repeated (image, region) rows."""
    check("Duplicate rows", int(features.duplicated(["image_id", "label"]).sum()), "<=",
          criterion("REQ-002", "duplicate_feature_rows_max"))


@pytest.mark.req("REQ-002")
def test_only_imgnnn_files_are_loaded(tmp_path, check):
    """Only files named IMGnnn.tif are loaded; copies, notes and scripts in the folder are ignored."""
    names = ["IMG001.tif", "IMG279 - Copy.tif", "Info.txt", "script.py", "IMG1234.tif", "img002.tif"]
    for name in names:
        (tmp_path / name).write_bytes(b"")
    images, other = list_image_files(tmp_path)
    check("Files loaded", sorted(images), "==", ["IMG001"])
    check("Duplicate copy ignored", "IMG279 - Copy.tif", "in", other)
    check("Script ignored", "script.py", "in", other)



@pytest.mark.req("REQ-003")
def test_targets_are_binary(features, check):
    """Region labels are only 0 or 1."""
    check("Label values", set(features.target.unique().tolist()), "subset of", {0, 1})


@pytest.mark.req("REQ-003")
def test_lesion_regions_only_in_abnormal_images(features, check):
    """Lesion regions occur only in images the radiologist marked abnormal."""
    bad = features[(features.target == 1) & (~features.image_abnormal)]
    check("Lesion regions in normal images", len(bad), "<=",
          criterion("REQ-003", "lesion_regions_in_normal_images_max"), detail=str(bad.image_id.unique()))


@pytest.mark.req("REQ-003")
def test_target_follows_overlap_rule(features, cfg, check):
    """Each region is a lesion exactly when its overlap with the lesion mask reaches the rule's threshold."""
    expected = (features.overlap >= cfg["labels"]["min_overlap"]).astype(int)
    check("Regions whose label breaks the overlap rule", int((features.target != expected).sum()), "==", 0)
    check("Overlap values outside [0, 1]", int((~features.overlap.between(0, 1)).sum()), "==", 0)


@pytest.mark.req("REQ-003")
def test_every_abnormal_image_has_a_lesion_in_its_mask(images, check):
    """Every included abnormal image has at least one lesion in its mask."""
    abnormal = images[images.included & images.abnormal]
    empty = abnormal[abnormal.lesions_total == 0].image_id.tolist()
    check("Abnormal images checked", len(abnormal), ">", 0)
    check("Abnormal images with an empty mask", len(empty), "==", 0, detail=str(empty))


@pytest.mark.req("REQ-003")
def test_metadata_codes_from_vocabulary(cfg, check):
    """All abnormality codes in the source metadata come from the documented vocabulary."""
    path = Path(cfg["paths"]["raw_dir"]) / cfg["dmid"]["metadata"]
    if not path.exists():
        pytest.skip("DMID metadata not available")
    meta = read_metadata(path)       # raises on any unknown code
    check("Codes used in the metadata", set().union(*meta.classes), "subset of", LESION_CODES)



@pytest.mark.req("REQ-004")
def test_class_balance_report_and_minimum_counts(features, images, cfg, check):
    """A class balance report is written, and each split has enough lesions, abnormal and normal images."""
    inc = images[images.included]
    report = {}
    for split in ("train", "test"):
        f, i = features[features.split == split], inc[inc.split == split]
        report[split] = dict(regions=len(f), lesion_regions=int(f.target.sum()),
                             lesion_fraction=round(float(f.target.mean()), 4),
                             images=len(i), abnormal_images=int(i.abnormal.sum()),
                             normal_images=int((~i.abnormal).sum()))
    out = Path(cfg["paths"]["report_dir"]) / "class_balance.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    attach_table("Class balance", pd.DataFrame(report).T.reset_index(names="split"))
    for split, r in report.items():
        check(f"Lesion regions in {split}", r["lesion_regions"], ">=",
              criterion("REQ-004", "lesion_regions_per_split_min"))
        check(f"Normal images in {split}", r["normal_images"], ">=",
              criterion("REQ-004", "normal_images_per_split_min"))
        check(f"Abnormal images in {split}", r["abnormal_images"], ">=",
              criterion("REQ-004", "abnormal_images_per_split_min"))



@pytest.mark.req("REQ-005")
def test_working_image_sizes_in_documented_formats(images, check):
    """Working-scale images fall into the documented size formats."""
    sizes = images[images.included].groupby(["height", "width"]).size()
    # Sizes within 3 pixels of a format already seen (rounding after downsampling) are the same format.
    formats: list[tuple[float, float]] = []
    for h, w in sorted(sizes.index):
        if not any(abs(h - fh) <= 3 and abs(w - fw) <= 3 for fh, fw in formats):
            formats.append((h, w))
    attach_table("Image sizes at working scale", sizes.rename("images").reset_index())
    check("Distinct size formats", len(formats), "<=", criterion("REQ-005", "sizes_max_distinct"),
          detail=str(formats))


@pytest.mark.req("REQ-005")
def test_source_images_are_8bit_greyscale(raw_images_dir, images, check):
    """A sample of source images is 8-bit with identical colour channels (greyscale)."""
    import tifffile
    sample = images[images.included].sample(15, random_state=0).image_id
    rows = []
    for image_id in sample:
        arr = tifffile.imread(raw_images_dir / f"{image_id}.tif")
        grey = arr.ndim == 2 or (np.array_equal(arr[..., 0], arr[..., 1]) and np.array_equal(arr[..., 0], arr[..., 2]))
        rows.append(dict(image_id=image_id, shape=str(arr.shape), dtype=str(arr.dtype), greyscale=grey))
    table = pd.DataFrame(rows)
    attach_table("Sampled source images", table)
    check("Images sampled", len(table), "==", 15)
    check("Images not 8-bit", int((table.dtype != "uint8").sum()), "==", 0)
    check("Images not greyscale", int((~table.greyscale).sum()), "==", 0)


@pytest.mark.req("REQ-005")
def test_mask_present_exactly_for_abnormal_images(images, check):
    """An included image has lesions in its mask if and only if it is marked abnormal."""
    inc = images[images.included]
    check("Images where abnormal and mask disagree", int((inc.abnormal != (inc.lesions_total > 0)).sum()), "==", 0)



@pytest.mark.req("REQ-006")
def test_no_missing_or_infinite_feature_values(features, check):
    """No feature value is missing or infinite."""
    x = features[FEATURE_NAMES].to_numpy()
    check("Feature values checked", x.size, ">", 0)
    check("Missing or infinite values", int((~np.isfinite(x)).sum()), "<=", criterion("REQ-006", "missing_values_max"))


@pytest.mark.req("REQ-006")
def test_features_within_mathematical_ranges(features, check):
    """Every feature stays inside its mathematical range."""
    ranges = {"mean": (0, 1), "std": (0, 0.5), "entropy": (0, 8),
              **{f"contrast_{a}": (0, 1) for a in (0, 45, 90, 135)},
              **{f"correlation_{a}": (-1 - 1e-9, 1 + 1e-9) for a in (0, 45, 90, 135)}}
    table = pd.DataFrame([dict(feature=f, allowed_min=lo, allowed_max=hi, observed_min=features[f].min(),
                               observed_max=features[f].max(), out_of_range=int((~features[f].between(lo, hi)).sum()))
                          for f, (lo, hi) in ranges.items()])
    attach_table("Feature ranges", table)
    attach_json("Allowed ranges", json.dumps({k: list(v) for k, v in ranges.items()}))
    check("Values out of range, all features", int(table.out_of_range.sum()), "==", 0)
