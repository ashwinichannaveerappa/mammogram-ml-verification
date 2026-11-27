"""Shared verification helpers: requirements, the model under test, image perturbations."""
import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from mammo.config import PROJECT_ROOT
from mammo.features import FEATURE_NAMES
from mammo.models import scores

REQUIREMENTS_FILE = PROJECT_ROOT / "validation" / "requirements.yaml"
RISKS_FILE = PROJECT_ROOT / "validation" / "risks.yaml"
BASELINE_FILE = PROJECT_ROOT / "validation" / "baseline_metrics.json"


@cache
def requirements() -> dict[str, dict]:
    data = yaml.safe_load(REQUIREMENTS_FILE.read_text())
    reqs = {r["id"]: r for r in data["requirements"]}
    if len(reqs) != len(data["requirements"]):
        raise ValueError("Duplicate requirement ids in requirements.yaml")
    return reqs


def criterion(req_id: str, key: str):
    """Acceptance value for one requirement, e.g. criterion('REQ-010', 'sensitivity_min')."""
    try:
        return requirements()[req_id]["acceptance"][key]
    except KeyError:
        raise KeyError(f"{req_id} has no acceptance criterion '{key}'") from None


def known_anomalies() -> dict[str, dict]:
    data = yaml.safe_load(REQUIREMENTS_FILE.read_text())
    return {a["id"]: a for a in data.get("known_anomalies", [])}


def risks() -> dict[str, dict]:
    return {r["id"]: r for r in yaml.safe_load(RISKS_FILE.read_text())["risks"]}


@dataclass
class ModelUnderTest:
    model: object
    meta: dict

    @classmethod
    def load(cls, model_dir: Path | str) -> "ModelUnderTest":
        model_dir = Path(model_dir)
        model_path, meta_path = model_dir / "best_model.joblib", model_dir / "metadata.json"
        if not model_path.exists() or not meta_path.exists():
            raise FileNotFoundError(f"No trained model in {model_dir}. Run: make train")
        return cls(joblib.load(model_path), json.loads(meta_path.read_text()))

    def score(self, features: pd.DataFrame) -> np.ndarray:
        if features.empty:
            return np.array([])
        return scores(self.model, features[FEATURE_NAMES])

    def image_score(self, features: pd.DataFrame) -> float:
        """Most suspicious region in the image. An image with no candidates scores -inf."""
        s = self.score(features)
        return float(s.max()) if len(s) else float("-inf")


# Perturbations for metamorphic tests. Each returns a valid [0, 1] image.

def add_noise(img: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = img + rng.normal(0, sigma, img.shape) * (img > 0)      # noise on the breast, not on the black background
    return np.clip(out, 0, 1)


def shift_brightness(img: np.ndarray, delta: float) -> np.ndarray:
    return np.clip(np.where(img > 0, img + delta, 0), 0, 1)


def scale_contrast(img: np.ndarray, factor: float) -> np.ndarray:
    breast = img > 0
    centre = img[breast].mean() if breast.any() else 0.5
    return np.clip(np.where(breast, centre + (img - centre) * factor, 0), 0, 1)
