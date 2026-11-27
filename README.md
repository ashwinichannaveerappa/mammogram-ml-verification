# Mammogram abnormality classifier: SaMD-style verification of an ML model

[![verification](https://github.com/ashwinichannaveerappa/mammogram-ml-verification/actions/workflows/ci.yml/badge.svg)](https://github.com/ashwinichannaveerappa/mammogram-ml-verification/actions/workflows/ci.yml)

This project trains a model that marks suspicious regions in mammograms. Then it verifies that model the way a regulated team verifies **Software as a Medical Device (SaMD)**.

The model is simple on purpose. The focus is the verification around it:

- requirements with measurable acceptance criteria
- data integrity checks
- performance checks with confidence intervals
- metamorphic robustness tests, regression and drift checks
- an ISO 14971-style risk table
- a quality gate in CI that blocks a model that fails its requirements

**About this project.** I built this to learn ML model testing hands-on. It starts from my 2010 bachelor's project and rebuilds it as a modern, tested Python pipeline.

**Verification report:** [Allure report](https://ashwinichannaveerappa.github.io/mammogram-ml-verification/), rebuilt on every push to main. It shows what each test checked, the expected and actual values, and the result.

**Not for clinical use.** It follows ideas from IEC 62304, ISO 14971, ISO 13485 and Good Machine Learning Practice. It does not claim to comply with any of them.

## At a glance

```mermaid
flowchart TB
    REQ[("requirements.yaml + risks.yaml<br/>20 requirements, 10 risks")]
    subgraph DATA["1 Data"]
        direction LR
        D1[DMID images<br/>and metadata] --> D2[Loader and<br/>duplicate check] --> D3[Split by image<br/>copies kept together]
    end
    subgraph MODEL["2 Model"]
        direction LR
        M1[Preprocess<br/>flip, background, CLAHE] --> M2[Segment<br/>candidate regions] --> M3[11 features<br/>per region] --> M4[NB, RF, SVM<br/>threshold from training]
    end
    subgraph VERIFY["3 Verification suites"]
        direction LR
        V1[Unit] ~~~ V2[Data] ~~~ V3[Performance] ~~~ V4[Robustness] ~~~ V5[Regression] ~~~ V6[Drift]
    end
    subgraph EVIDENCE["4 Evidence, generated on every run"]
        direction LR
        E1[Allure report<br/>expected vs actual] ~~~ E2[Traceability<br/>matrix] ~~~ E3[Risk table] ~~~ E4[Model card]
    end
    DATA --> MODEL --> VERIFY --> EVIDENCE
    REQ -. acceptance criteria .-> VERIFY
    EVIDENCE --> G{Quality gate}
    G -->|development build| OK[Green<br/>known anomalies listed]
    G -->|release candidate| BLK[Blocked until every<br/>requirement is met]
```

## Why

Radiologists read many mammograms, and small lesions get missed. A tool that points at suspicious regions could help. But only if you can prove how well it works, where it fails, and that it still works after every change.

## Quick start

You need Python 3.11 and `make`.

```bash
make setup
```

```bash
make all
```

`make all` takes about 2 minutes. It trains three models, runs all tests, applies the quality gate, and rebuilds the [traceability matrix](docs/traceability_matrix.md), [risk table](docs/risk_table.md) and [model card](docs/model_card.md).

It uses the feature table already in the repo. The robustness tests need the raw images, so they are skipped without them. The gate reports the skip.

To rebuild everything from the raw images (4.7 GB download, about 3 more minutes):

```bash
make full
```

`make help` lists every step. Jenkins, GitHub Actions and a laptop all run the same commands.

## Results

Test set: 117 images, 2,543 candidate regions, 109 of them lesions. Values in brackets are 95% confidence intervals.

| Model | Region AUC | Region sensitivity | Region specificity | False positives per image | Image AUC |
|---|---|---|---|---|---|
| Naive Bayes (the 2010 model) | 0.795 [0.748, 0.838] | 0.807 [0.726, 0.876] | 0.606 [0.580, 0.630] | 8.2 | 0.518 [0.412, 0.631] |
| Random Forest | 0.808 [0.766, 0.849] | 0.844 [0.780, 0.906] | 0.542 [0.517, 0.568] | 9.5 | 0.673 [0.580, 0.768] |
| **SVM (chosen)** | **0.803 [0.752, 0.849]** | **0.798 [0.716, 0.868]** | **0.644 [0.617, 0.671]** | **7.4** | **0.667 [0.565, 0.765]** |

For whole images, the chosen model has sensitivity 0.851 and specificity **0.340**.

What this means:

- The model separates lesion regions from normal regions fairly well (AUC about 0.80).
- The 2010 Naive Bayes model is almost as good as the newer ones.
- For whole images it is not useful. To catch 85% of abnormal images, it also flags 66% of normal ones. This is logged as **known anomaly ANOM-001** against REQ-014, and it blocks any release.
- 109 lesion regions is a small sample, so the intervals are wide.

The 2010 thesis reported 80% sensitivity and 82.6% specificity, but on only 125 regions from 11 images. Those numbers cannot be compared with these.

## How verification works

Each verification layer answers one question:

| Layer | Question | Runs without images |
|---|---|---|
| 1. Unit | Does each step do what it claims, and reject bad input? | Yes |
| 2. Data | Is the data clean and correctly labelled, and is the test set truly unseen? | Yes |
| 3. Performance | Does the model meet its acceptance criteria, including the lower confidence bound? | Yes |
| 4. Robustness (metamorphic) | Does the decision hold when the image changes slightly (mirror, noise, brightness, contrast)? | No, skipped with a reason |
| 5. Regression | Is it at least as good as the approved baseline, and exactly reproducible? | Yes |
| 6. Drift | Would we notice if new data looked different from the training data? | Yes |

How the pieces fit:

- **Requirements** ([validation/requirements.yaml](validation/requirements.yaml)): 20 requirements, each with acceptance criteria and linked risks. A test links to its requirement with `@pytest.mark.req("REQ-010")`.
- **Quality gate** ([src/mammo/quality_gate.py](src/mammo/quality_gate.py)): fails on any failed test or untested requirement. For a release candidate, it also fails on skipped tests and open known anomalies.
- **[Allure report](https://ashwinichannaveerappa.github.io/mammogram-ml-verification/)**: every test shows its requirement, acceptance criteria, linked risks, and one line per check with expected value, actual value and result. Evidence tables are attached, such as the confusion matrix and per-image robustness scores.
- **Generated documents**: the traceability matrix, risk table and model card are rebuilt from test results on every run. Nobody edits them by hand.
- **The tests were tested.** I broke the code on purpose (no hole filling, no flipping, background leaking into features). Each broken version fails the suite.

## How it is built

### The image chain

One function, `extract_candidates`, runs the whole chain. Training, the dataset builder and the robustness tests all use it, so one change is tested everywhere.

```mermaid
flowchart LR
    A[Mammogram<br/>6000 x 4750, 8-bit] --> B[Reduce 8x<br/>scale to 0..1]
    B --> C[Auto flip<br/>chest wall left]
    C --> D[Breast mask<br/>largest region, holes filled]
    D --> E[CLAHE<br/>local contrast]
    E --> F[h-dome segmentation<br/>about 23 regions per image]
    F --> G[11 features<br/>mean, std, entropy,<br/>GLCM contrast, correlation]
    G --> H[Model score<br/>per region]
    H --> I[Region flagged if<br/>score above threshold]
    H --> J[Image flagged if<br/>best region above threshold]
```

### From requirement to evidence

Acceptance criteria live in one file. Tests read the numbers from there, so a test and its criterion cannot get out of sync.

```mermaid
flowchart LR
    R["REQ-010<br/>sensitivity_min: 0.75"] --> T["@pytest.mark.req('REQ-010')<br/>test_region_sensitivity"]
    T --> C["check('Region sensitivity',<br/>actual, '>=', criterion)"]
    C --> J[JUnit XML<br/>with requirement ids]
    C --> A[Allure step<br/>expected 0.75, actual 0.798, PASS]
    J --> G[Quality gate]
    J --> M[Traceability matrix<br/>risk table, model card]
    K[(risks.yaml)] --> M
```

### The CI pipeline

```mermaid
flowchart LR
    S1[Checkout] --> S2[Pipeline plan<br/>RUN or SKIP + reason] --> S3[Setup<br/>pinned packages] --> S4[Lint and<br/>config check]
    S4 --> S5[Unit] --> S6[Build features<br/>from images, optional] --> S7[Data] --> S8[Train]
    S8 --> P1[Performance] & P2[Robustness] & P3[Regression] & P4[Drift]
    P1 & P2 & P3 & P4 --> Q{Quality gate}
    Q --> TR[Traceability]
    TR --> AP[Release approval<br/>qa-release sign-off] --> AR[Archive evidence<br/>fingerprinted]
```

- A failing suite turns its stage red but the pipeline continues, so the gate sees every result.
- Approval and archiving run only for a green release candidate.
- Parameters: test scope (`smoke`, `regression`, `full`), data source (repo feature table or DMID images), release candidate.

Run Jenkins locally at `localhost:8080` with `jenkins/docker-compose.yml`, or without Docker:

```bash
jenkins/run-local.sh snapshot
```

```bash
JENKINS_ADMIN_PASSWORD=... JENKINS_APPROVER_PASSWORD=... jenkins/run-local.sh start
```

`snapshot` copies your working files into a local repo, so Jenkins can build changes you have not committed. GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs the same steps on every push.

### Code map

| Module | What it does |
|---|---|
| `data_io.py` | Reads DMID metadata, images and masks. Cleans the metadata or rejects it. |
| `duplicates.py`, `split.py` | Finds copies of the same image. Splits by image and keeps copies together. |
| `preprocess.py`, `segment.py`, `features.py` | The 2010 pipeline: flip, background removal, CLAHE, segmentation, texture features. |
| `pipeline.py` | The whole image chain in one function. |
| `labels.py`, `dataset.py` | Labels regions from lesion masks. Builds the feature table. |
| `models.py`, `evaluate.py`, `train.py` | Three models, metrics, thresholds, confidence intervals. |
| `validation.py`, `drift.py`, `evidence.py` | Test helpers: requirements, model loading, image changes, drift statistics, expected vs actual checks. |
| `quality_gate.py` | The release rules. |
| `reporting/` | Reads test results. Writes the traceability matrix, risk table, model card and baseline. |

### Design rules

1. **One source of truth.** Acceptance criteria live only in `requirements.yaml`. Settings live only in `configs/config.yaml`.
2. **Evidence is generated, never typed.** Reports are rebuilt from test results.
3. **Tests do not trust the code.** Performance tests recompute every metric from the saved model.
4. **No result without inputs.** Missing data or model fails the test. Only robustness may skip, and the gate names it.
5. **The test set is used once.** Tuning, model choice and thresholds use training data only.
6. **Fail loudly.** Bad images, unknown codes and invalid settings raise clear errors.
7. **Known problems stay visible.** An unmet requirement stays as an expected failure with a named anomaly. The test is not deleted and the threshold is not lowered.
8. **Same commands everywhere.** Every CI stage is a `make` target that also runs on a laptop.

### Key modelling choices

- **Regions, like the thesis.** Each image is cut into candidate regions and each region is scored. An image is flagged if its highest-scoring region is above a threshold.
- **Images are reduced 8 times**, so the whole pipeline runs in about a minute.
- **Segmentation is tuned for recall** on training images. A lesion with no region can never be found. 87% of lesions get a region.
- **Duplicates are kept together.** The dataset has the same mammogram under different ids. A pixel check finds them, and the split keeps them on the same side.
- **Thresholds are set on training data** for 80% sensitivity, then frozen. Missing a cancer is worse than a false alarm.
- **Confidence intervals resample whole images**, because regions from one image are related.

## Limits

- Not usable clinically: whole-image specificity is 0.34 (ANOM-001).
- DMID has no patient ids. Different views of the same woman may end up in both train and test (RISK-005).
- One dataset from one source. Performance on other data is unknown.
- 41 abnormal images have no lesion mask and were left out.
- Some thresholds (REQ-010 to REQ-013) were set after the first results, to guard against regression. The requirements file says so.
- Robustness uses small synthetic changes on 30 images. The decision is fragile: a small brightness change flipped 3 of 30 images, right at the limit of REQ-022.
- The Jenkins Docker setup was written but not run, because the build machine has no Docker. The same Jenkins setup was run without Docker.

## Next steps

1. Fix ANOM-001 with shape, size and location features, or a small CNN on region patches.
2. Report lesions found, not just regions, with an FROC curve.
3. Test on a second dataset, such as CBIS-DDSM.
4. Calibrate the scores and add a requirement on calibration error.
5. Check results by breast density and view.

## Data

Uses DMID (CC BY 4.0). See [data/README.md](data/README.md) for the source, citation, licence and the data problems found.

## About me

I graduated in Medical Electronics and have experience in software verification in the regulated medical device industry. My bachelor's project detected mammogram abnormalities in MATLAB with a Naive Bayes classifier. This project rebuilds it in Python and adds the verification I would expect before trusting any model in a regulated product.
