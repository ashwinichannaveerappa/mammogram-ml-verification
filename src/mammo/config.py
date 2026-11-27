"""Load and validate configs/config.yaml.

Validate only: python -m mammo.config
"""
import os
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"

REQUIRED_SECTIONS = ("seed", "paths", "preprocess", "segment", "features", "split", "training", "evaluation")


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    # Make every path absolute, relative to the project root.
    cfg["paths"] = {k: str(PROJECT_ROOT / v) for k, v in cfg["paths"].items()}
    # CI agents may keep the large image set outside the workspace.
    if os.environ.get("MAMMO_DATA_DIR"):
        cfg["paths"]["raw_dir"] = os.environ["MAMMO_DATA_DIR"]
    return cfg


def validate_config(cfg: dict) -> None:
    """Raise ValueError with a clear message if any setting is missing or out of range."""
    from mammo.features import FeatureParams
    from mammo.segment import SegmentParams

    missing = [s for s in REQUIRED_SECTIONS if s not in cfg]
    if missing:
        raise ValueError(f"Config is missing sections: {missing}")
    if not isinstance(cfg["seed"], int):
        raise ValueError("seed must be an integer")
    p = cfg["preprocess"]
    if not 0 < p["background_threshold"] < 1:
        raise ValueError("preprocess.background_threshold must be between 0 and 1")
    if not 0 < p["clahe_clip_limit"] <= 1:
        raise ValueError("preprocess.clahe_clip_limit must be in (0, 1]")
    SegmentParams.from_config(cfg)
    FeatureParams.from_config(cfg)
    s = cfg["split"]
    if not 0 < s["test_size"] < 1:
        raise ValueError("split.test_size must be between 0 and 1")
    if s["cv_folds"] < 2:
        raise ValueError("split.cv_folds must be at least 2")
    t = cfg["training"]
    if not 0 < t["target_sensitivity"] <= 1:
        raise ValueError("training.target_sensitivity must be in (0, 1]")
    e = cfg["evaluation"]
    if e["bootstrap_reps"] < 100:
        raise ValueError("evaluation.bootstrap_reps must be at least 100")
    if not 0 < e["ci_level"] < 1:
        raise ValueError("evaluation.ci_level must be between 0 and 1")


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CONFIG
    try:
        validate_config(load_config(path))
    except (ValueError, KeyError, TypeError) as e:
        print(f"Config INVALID ({path}): {e}")
        return 1
    print(f"Config OK ({path})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
