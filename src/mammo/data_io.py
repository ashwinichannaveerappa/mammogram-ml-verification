"""Read DMID images, lesion masks and metadata.

Metadata codes are normalised against an explicit list. Unknown values raise an error.
Coordinates: x is the column, y is the row, from the top-left of the full-size image.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from skimage.transform import downscale_local_mean

IMAGE_NAME = re.compile(r"^IMG(\d{3})\.tif$")
LESION_CODES = {"CALC", "CIRC", "SPIC", "MISC", "ARCH", "ASYM"}
CODE_FIXES = {"CLAC": "CALC"}               # known typo in the source file
TISSUES = {"F", "G", "D"}
SEVERITIES = {"B", "M", "N"}                # N = not defined in the source
VIEW_PATTERN = re.compile(r"^(CC|MLO)(LT|RT|LRT)$")


def normalise_classes(raw: str) -> frozenset[str]:
    """'MISC + CALC ' -> {'CALC', 'MISC'}. 'NORM' -> empty set."""
    text = re.sub(r"\s+", "", str(raw)).upper()
    if text == "NORM":
        return frozenset()
    codes = {CODE_FIXES.get(c, c) for c in text.split("+") if c}
    unknown = codes - LESION_CODES
    if unknown or not codes:
        raise ValueError(f"Unknown abnormality code(s) {sorted(unknown) or raw!r}")
    return frozenset(codes)


def parse_view(raw: str) -> tuple[str, str | None]:
    """'MLOLT' -> ('MLO', 'L'). 'CCLRT' (ambiguous in the source) -> ('CC', None)."""
    text = re.sub(r"\s+", "", str(raw)).upper()
    m = VIEW_PATTERN.match(text)
    if not m:
        raise ValueError(f"Unknown view {raw!r}")
    side = {"LT": "L", "RT": "R", "LRT": None}[m.group(2)]
    return m.group(1), side


MISSING = {"", "-", "NAN"}                  # how the source writes "no value"


def parse_number(raw) -> float | None:
    """Coordinate or radius: a number, or None for the source's 'missing' markers."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    text = str(raw).strip()
    if text.upper() in MISSING:
        return None
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"Expected a number or '-', got {raw!r}") from None


def read_metadata(path: Path | str) -> pd.DataFrame:
    """One row per abnormality, or one row for a normal image.

    Columns: image_id, view, side, tissue, classes, severity, x, y, radius.
    """
    raw = pd.read_excel(path, header=None, dtype=object)
    ids = raw[0].astype(str).str.strip()
    rows = raw[ids.str.fullmatch(r"IMG\d{3}")]
    if rows.empty:
        raise ValueError(f"No image rows found in {path}")
    out = []
    for _, r in rows.iterrows():
        view, side = parse_view(r[1])
        tissue = str(r[2]).strip().upper()
        tissue = None if tissue in MISSING else tissue
        if tissue is not None and tissue not in TISSUES:
            raise ValueError(f"{r[0]}: unknown tissue {r[2]!r}")
        classes = normalise_classes(r[3])
        severity = None if pd.isna(r[4]) else str(r[4]).strip().upper()
        if classes and severity not in SEVERITIES:
            raise ValueError(f"{r[0]}: abnormal row with severity {r[4]!r}")
        if not classes and severity is not None:
            raise ValueError(f"{r[0]}: normal row with severity {r[4]!r}")
        coords = [parse_number(v) for v in (r[5], r[6], r[7])]
        out.append(dict(image_id=str(r[0]).strip(), view=view, side=side, tissue=tissue,
                        classes=classes, severity=severity,
                        x=coords[0], y=coords[1], radius=coords[2]))
    return pd.DataFrame(out)


def image_table(meta: pd.DataFrame) -> pd.DataFrame:
    """One row per image: view, side, tissue, abnormal, lesion count, worst severity."""
    def worst(sev):
        s = set(sev.dropna())
        return "M" if "M" in s else "B" if "B" in s else "N" if "N" in s else None

    g = meta.groupby("image_id", sort=True)
    for col in ("view", "side", "tissue"):
        n = g[col].nunique(dropna=False)
        if (n > 1).any():
            raise ValueError(f"Images with conflicting {col}: {list(n[n > 1].index)}")
    return pd.DataFrame({
        "view": g["view"].first(),
        "side": g["side"].first(),
        "tissue": g["tissue"].first(),
        "abnormal": g["classes"].apply(lambda s: any(len(c) for c in s)),
        "n_lesions": g["classes"].apply(lambda s: sum(1 for c in s if c)),
        "severity": g["severity"].apply(worst),
    }).reset_index()


def list_image_files(folder: Path | str) -> tuple[dict[str, Path], list[str]]:
    """Return ({image_id: path} for files named IMGnnn.tif, [names of everything else])."""
    images, other = {}, []
    for p in sorted(Path(folder).iterdir()):
        m = IMAGE_NAME.match(p.name)
        if m:
            images[f"IMG{m.group(1)}"] = p
        else:
            other.append(p.name)
    return images, other


def _first_channel(arr: np.ndarray, path: Path) -> np.ndarray:
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[2] in (3, 4):
        rgb = arr[..., :3]
        if not (np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 0], rgb[..., 2])):
            raise ValueError(f"{path.name}: colour channels differ, expected a greyscale image")
        return arr[..., 0]
    raise ValueError(f"{path.name}: unexpected image shape {arr.shape}")


def read_image(path: Path | str, downsample: int) -> np.ndarray:
    """Read a DMID TIFF as a greyscale float image in [0, 1], reduced by `downsample` in each direction."""
    path = Path(path)
    arr = _first_channel(tifffile.imread(path), path)
    if arr.dtype != np.uint8:
        raise ValueError(f"{path.name}: expected 8-bit pixels, got {arr.dtype}")
    img = arr.astype(np.float64) / 255.0
    if downsample > 1:
        img = downscale_local_mean(img, (downsample, downsample))
    return np.clip(img, 0.0, 1.0)


def read_lesion_mask(path: Path | str, downsample: int) -> np.ndarray:
    """Read a DMID ROI mask as a boolean array at the same scale as read_image."""
    path = Path(path)
    mask = _first_channel(tifffile.imread(path), path) > 0
    if downsample > 1:
        mask = downscale_local_mean(mask.astype(np.float64), (downsample, downsample)) >= 0.5
    return mask
