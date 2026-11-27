"""Approve the current verified metrics as the regression baseline (REQ-030).

Run with `make baseline` after a reviewed change, and review the diff.
"""
import json
from datetime import UTC, datetime
from pathlib import Path

from mammo.config import load_config
from mammo.validation import BASELINE_FILE


def main() -> None:
    cfg = load_config()
    src = Path(cfg["paths"]["report_dir"]) / "verified_metrics.json"
    if not src.exists():
        raise SystemExit(f"{src} not found. Run the performance suite first: make test-performance")
    verified = json.loads(src.read_text())
    keep = ("sensitivity", "specificity", "precision", "roc_auc", "average_precision", "false_positives_per_image")
    baseline = dict(model=verified["model"], approved_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    region={k: round(verified["region"][k], 4) for k in keep})
    BASELINE_FILE.write_text(json.dumps(baseline, indent=2) + "\n")
    print(f"Baseline written to {BASELINE_FILE}. Review and commit the change.")


if __name__ == "__main__":
    main()
