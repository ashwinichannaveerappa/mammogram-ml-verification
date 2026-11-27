# Model card: mammogram region classifier

Generated 2026-11-27 09:25 UTC from the training metrics, model metadata and test results. Do not edit by hand.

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
| Chosen model | svm (highest mean cross-validated ROC AUC on training images) |
| Input | 11 features per candidate region: mean, std, entropy, GLCM contrast and correlation at 0, 45, 90, 135 degrees |
| Region threshold | -0.5361 (chosen on training data for 80% region sensitivity) |
| Image threshold | 0.9576 (chosen on training data for 80% image sensitivity) |
| Seed | 42 |
| Feature table SHA-256 | `b591574d9c3e491a...` |
| Libraries | Python 3.11.18, scikit-learn 1.9.1, NumPy 2.4.6 |

## Data

- Source: DMID, figshare 10.6084/m9.figshare.24522883 v2, CC BY 4.0.
- 510 images in the metadata, 469 used.
  Excluded: {'abnormal but no lesion mask': 41}.
- 8 groups of near-duplicate images found by pixel content and kept on one side of the split.
- 10548 candidate regions, of which 486 overlap a lesion.
- Segmentation proposes a region for 321 of 384 lesions.
  The others can never be found by the classifier.
- Split by image (duplicates grouped), 75% train and 25% test, stratified by abnormality and severity.

| Split | Images | Abnormal | Normal | Regions | Lesion regions | Lesion share |
|---|---|---|---|---|---|---|
| train | 352 | 202 | 150 | 8005 | 377 | 4.7% |
| test | 117 | 67 | 50 | 2543 | 109 | 4.3% |

## Performance on held-out test images

Test set: 117 images (63 with a lesion region), 2543 regions,
109 lesion regions. Values are point estimates with 95% bootstrap confidence
intervals, resampling whole images (2000 resamples).

| Model | CV ROC AUC (train) | Region ROC AUC | Region sensitivity | Region specificity | False positives / image | Image ROC AUC |
|---|---|---|---|---|---|---|
| naive_bayes | 0.777 ± 0.051 | 0.795 [0.748, 0.838] | 0.807 [0.726, 0.876] | 0.606 [0.580, 0.630] | 8.2 | 0.518 [0.412, 0.631] |
| random_forest | 0.783 ± 0.027 | 0.808 [0.766, 0.849] | 0.844 [0.780, 0.906] | 0.542 [0.517, 0.568] | 9.5 | 0.673 [0.580, 0.768] |
| svm (chosen) | 0.799 ± 0.034 | 0.803 [0.752, 0.849] | 0.798 [0.716, 0.868] | 0.644 [0.617, 0.671] | 7.4 | 0.667 [0.565, 0.765] |

Chosen model at the image threshold: image sensitivity 0.851 [0.764, 0.934],
image specificity 0.340 [0.211, 0.479].

## Verification status

19 of 20 requirements pass. Full detail in [traceability_matrix.md](traceability_matrix.md)
and [risk_table.md](risk_table.md).

- REQ-001: PASS
- REQ-002: PASS
- REQ-003: PASS
- REQ-004: PASS
- REQ-005: PASS
- REQ-006: PASS
- REQ-010: PASS
- REQ-011: PASS
- REQ-012: PASS
- REQ-013: PASS
- REQ-014: KNOWN ANOMALY (ANOM-001)
- REQ-020: PASS
- REQ-021: PASS
- REQ-022: PASS
- REQ-023: PASS
- REQ-030: PASS
- REQ-031: PASS
- REQ-040: PASS
- REQ-050: PASS
- REQ-051: PASS

## Limitations

- **Small number of positives.** About 109 lesion regions in the test set. Confidence intervals are wide
  and a few cases can move a metric by several points.
- **Image-level performance is poor** (known anomaly ANOM-001). Almost every breast contains lesion-like regions;
  11 texture features cannot separate them well. About 7 false regions are flagged per image.
- **No patient ids in DMID.** Two views of the same woman can be split between training and test. Identical copies are
  caught, different views are not.
- **One source, several scanner formats.** All images come from one dataset with several image sizes and unknown pixel
  spacing. Performance on other sites or scanners is unknown.
- **41 abnormal images have no lesion mask** and were left out, which may bias the abnormal set.
- Robustness was tested on 30 held-out images for small noise, brightness, contrast and flip changes only.

## How to reproduce

```bash
make setup && make data && make split features train test traceability
```
