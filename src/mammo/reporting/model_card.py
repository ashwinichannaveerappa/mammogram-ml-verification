"""Write docs/model_card.md from the metrics, model metadata, build info and test results."""
import json
from pathlib import Path

from mammo.config import PROJECT_ROOT

DOCS = PROJECT_ROOT / "docs"


def _load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _ci(value: float, ci: list[float] | None) -> str:
    return f"{value:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else f"{value:.3f}"


def _balance_table(balance: dict) -> str:
    if not balance:
        return "- Class balance: see reports/class_balance.json (written by the data suite)."
    lines = ["", "| Split | Images | Abnormal | Normal | Regions | Lesion regions | Lesion share |",
             "|---|---|---|---|---|---|---|"]
    for split, b in balance.items():
        lines.append(f"| {split} | {b['images']} | {b['abnormal_images']} | {b['normal_images']} | {b['regions']} "
                     f"| {b['lesion_regions']} | {b['lesion_fraction']:.1%} |")
    return "\n".join(lines)


def write_model_card(cfg: dict, trace: dict, stamp: str) -> Path:
    reports = Path(cfg["paths"]["report_dir"])
    metrics = _load(reports / "metrics.json")
    meta = _load(Path(cfg["paths"]["model_dir"]) / "metadata.json")
    build = _load(Path(cfg["paths"]["features_csv"]).parent / "build_info.json")
    balance = _load(reports / "class_balance.json")
    if not metrics or not meta:
        raise FileNotFoundError("metrics.json or model metadata missing. Run: make train")

    best = metrics["chosen_model"]
    m = metrics["models"][best]
    level = int(metrics["ci_level"] * 100)
    status = {r["id"]: r["status"] for r in trace["requirements"]}
    passed = sum(s.startswith("PASS") for s in status.values())

    rows = []
    for name, r in metrics["models"].items():
        rows.append(f"| {name}{' (chosen)' if name == best else ''} | {r['cv_roc_auc_mean']:.3f} ± {r['cv_roc_auc_std']:.3f} "
                    f"| {_ci(r['region']['roc_auc'], r['region_ci']['roc_auc'])} "
                    f"| {_ci(r['region']['sensitivity'], r['region_ci']['sensitivity'])} "
                    f"| {_ci(r['region']['specificity'], r['region_ci']['specificity'])} "
                    f"| {r['region']['false_positives_per_image']:.1f} "
                    f"| {_ci(r['image']['roc_auc'], r['image_ci']['roc_auc'])} |")

    ts = metrics["test_set"]
    text = f"""# Model card: mammogram region classifier

Generated {stamp} from the training metrics, model metadata and test results. Do not edit by hand.

> **Not for clinical use.** This model is a research and portfolio prototype. It has not been
> clinically validated, it does not meet the clinical-level requirement REQ-014, and it must not be
> used to make or support any decision about a patient.

## Intended use

Demonstrate how a machine learning component of a Software as a Medical Device (SaMD) can be
verified: requirements, data checks, performance with confidence intervals, robustness, regression,
drift and traceability. The model flags candidate regions in a digital mammogram that may contain
an abnormality (mass, calcification cluster, distortion or asymmetry).

Out of scope: diagnosis, malignancy prediction, screening triage, any use on real patients.

## Model

| Item | Value |
|---|---|
| Chosen model | {best} (highest mean cross-validated ROC AUC on training images) |
| Input | 11 features per candidate region: mean, std, entropy, GLCM contrast and correlation at 0, 45, 90, 135 degrees |
| Region threshold | {meta['threshold']:.4g} (chosen on training data for {metrics['target_sensitivity']:.0%} region sensitivity) |
| Image threshold | {meta['image_threshold']:.4g} (chosen on training data for {metrics['target_sensitivity']:.0%} image sensitivity) |
| Seed | {meta['seed']} |
| Feature table SHA-256 | `{meta['features_csv_sha256'][:16]}...` |
| Libraries | Python {meta['python']}, scikit-learn {meta['sklearn']}, NumPy {meta['numpy']} |

## Data

- Source: {build.get('source', 'DMID')}.
- {build.get('images_in_metadata', '?')} images in the metadata, {build.get('images_included', '?')} used.
  Excluded: {build.get('images_excluded', {})}.
- {build.get('duplicate_groups_with_copies', '?')} groups of near-duplicate images found by pixel content and kept on one side of the split.
- {build.get('regions', '?')} candidate regions, of which {build.get('positive_regions', '?')} overlap a lesion.
- Segmentation proposes a region for {build.get('lesions_hit', '?')} of {build.get('lesions_total', '?')} lesions.
  The others can never be found by the classifier.
- Split by image (duplicates grouped), 75% train and 25% test, stratified by abnormality and severity.
{_balance_table(balance)}

## Performance on held-out test images

Test set: {ts['images']} images ({ts['images_with_lesion']} with a lesion region), {ts['regions']} regions,
{ts['lesion_regions']} lesion regions. Values are point estimates with {level}% bootstrap confidence
intervals, resampling whole images ({metrics['bootstrap_reps']} resamples).

| Model | CV ROC AUC (train) | Region ROC AUC | Region sensitivity | Region specificity | False positives / image | Image ROC AUC |
|---|---|---|---|---|---|---|
{chr(10).join(rows)}

Chosen model at the image threshold: image sensitivity {_ci(m['image']['sensitivity'], m['image_ci']['sensitivity'])},
image specificity {_ci(m['image']['specificity'], m['image_ci']['specificity'])}.

## Verification status

{passed} of {len(status)} requirements pass. Full detail in [traceability_matrix.md](traceability_matrix.md)
and [risk_table.md](risk_table.md).

{chr(10).join(f'- {k}: {v}' for k, v in status.items())}

## Limitations

- **Small number of positives.** About {ts['lesion_regions']} lesion regions in the test set. Confidence intervals are wide
  and a few cases can move a metric by several points.
- **Image-level performance is poor** (known anomaly ANOM-001). Almost every breast contains lesion-like regions;
  11 texture features cannot separate them well. About {m['region']['false_positives_per_image']:.0f} false regions are flagged per image.
- **No patient ids in DMID.** Two views of the same woman can be split between training and test. Identical copies are
  caught, different views are not.
- **One source, several scanner formats.** All images come from one dataset with several image sizes and unknown pixel
  spacing. Performance on other sites or scanners is unknown.
- **{build.get('images_excluded', {}).get('abnormal but no lesion mask', 0)} abnormal images have no lesion mask** and were left out, which may bias the abnormal set.
- Robustness was tested on {30} held-out images for small noise, brightness, contrast and flip changes only.

## How to reproduce

```bash
make setup && make data && make split features train test traceability
```
"""
    path = DOCS / "model_card.md"
    path.write_text(text)
    return path
