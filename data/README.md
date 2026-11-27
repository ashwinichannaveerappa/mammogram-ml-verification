# Data

## Source

**DMID: Digital mammography Dataset for Breast Cancer Diagnosis Research.**
Oza P. et al. Figshare, version 2: https://doi.org/10.6084/m9.figshare.24522883

- Licence: **CC BY 4.0**. The figshare page also says the data is for research and education purposes.
  This project follows the stricter reading: research and education only.
- 510 full-field digital mammograms (TIFF), radiologist metadata, lesion masks for 269 images, text reports.

Please cite the dataset if you use this project or its feature table.

## What is in this repository

| File | Content | In git |
|---|---|---|
| `raw/` | Images, masks, metadata from figshare | No. Run `make data` (about 4.7 GB) |
| `processed/split.csv` | Train or test for every image, with its duplicate group | Yes |
| `processed/duplicates.json` | Image pairs that are near-identical copies | Yes |
| `processed/features.csv` | 11 features and the label for every candidate region | Yes |
| `processed/images.csv` | Per image: included or why not, size, candidates, lesions hit | Yes |
| `processed/build_info.json` | Settings and counts used to build the tables | Yes |

The processed tables are derived numbers, not pixels. Sharing them is allowed under CC BY 4.0 with
attribution. They let anyone retrain and verify the model in about a minute without downloading the images.

## Get the images

```bash
make data
```

The script downloads four files from figshare (images, masks, metadata, reports), checks each against
the MD5 checksum figshare publishes, and unzips them safely into `data/raw/`.

## What we found in the data

These findings drive several requirements and tests.

- **No patient ids.** Two views of the same woman cannot be linked. Recorded as RISK-005.
- **Duplicate images under different ids.** 8 pairs are near-identical (pixel correlation 0.99 or more),
  for example IMG034 and IMG172. One pair was split across train and test before the check existed.
  Duplicates are now kept together (REQ-001, REQ-002).
- **Extra files in the image folder:** `IMG279 - Copy.tif`, `Info.txt` and a Python script. Only files
  named `IMGnnn.tif` are loaded, and the script is never run.
- **Messy metadata:** extra spaces, `MISC + CALC` next to `MISC+CALC`, a `CLAC` typo, a view written
  `CCLRT`, `-` for missing values. The parser normalises these with an explicit list of accepted codes
  and rejects anything else (REQ-003).
- **41 abnormal images have no lesion mask.** They cannot be labelled at region level and are excluded.
- **Six image size formats** at working scale, from 750 x 594 down to 271 x 128, with unknown pixel
  spacing. Several scanners or digitisers were probably used (REQ-005, RISK-006).
- **Coordinates:** x is the column and y the row, counted from the top-left corner. Checked against the masks.
