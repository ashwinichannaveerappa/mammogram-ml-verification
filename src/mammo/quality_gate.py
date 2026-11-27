"""Release quality gate, decided from the JUnit results of all suites.

Rules:
1. At least one test ran.
2. No test failed or errored.
3. Release candidate only: no skipped or xfailed tests.
4. Every requirement is verified by at least one test, and its tests passed.
5. Release candidate only: no open known anomaly.

Usage: python -m mammo.quality_gate reports/junit [--release-candidate]
Exit code 0 = passed, 1 = failed.
"""
import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from mammo.config import PROJECT_ROOT
from mammo.reporting.results import TestResult, read_junit_dir

REQUIREMENTS_FILE = PROJECT_ROOT / "validation" / "requirements.yaml"


@dataclass
class GateResult:
    passed: bool
    counts: dict
    reasons: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def load_requirements(path: Path = REQUIREMENTS_FILE) -> tuple[list[str] | None, dict[str, str]]:
    """Requirement ids, and {requirement id: anomaly id} for open known anomalies."""
    if not path.exists():
        return None, {}
    data = yaml.safe_load(path.read_text())
    ids = [r["id"] for r in data["requirements"]]
    anomalies = {r["id"]: r.get("anomaly", "?") for r in data["requirements"] if r.get("status") == "known_anomaly"}
    return ids, anomalies


def evaluate(results: list[TestResult], requirement_ids: list[str] | None,
             release_candidate: bool, anomalies: dict[str, str] | None = None) -> GateResult:
    counts = Counter(r.outcome for r in results)
    counts = {k: counts.get(k, 0) for k in ("passed", "failed", "error", "skipped", "xfailed")}
    reasons, notes = [], []

    if not results:
        reasons.append("No tests ran")
    if counts["failed"] or counts["error"]:
        bad = [r.test_id for r in results if r.outcome in ("failed", "error")]
        reasons.append(f"{len(bad)} test(s) failed or errored: " + ", ".join(bad[:10]))
    if counts["skipped"]:
        msg = f"{counts['skipped']} test(s) skipped"
        if release_candidate:
            reasons.append(msg + " (not allowed for a release)")
        else:
            notes.append(msg)
    if counts["xfailed"]:
        msg = f"{counts['xfailed']} expected failure(s) from known anomalies"
        if release_candidate:
            reasons.append(msg + " (not allowed for a release)")
        else:
            notes.append(msg)

    if requirement_ids is None:
        notes.append("Requirement coverage not checked: validation/requirements.yaml not found")
    else:
        for req in requirement_ids:
            linked = [r for r in results if req in r.reqs]
            if not linked:
                reasons.append(f"{req} has no test")
                continue
            not_ok = [r for r in linked if r.outcome in ("failed", "error")
                      or (release_candidate and r.outcome in ("skipped", "xfailed"))]
            if not_ok:
                reasons.append(f"{req} not verified: {len(not_ok)} linked test(s) did not pass")
            elif all(r.outcome == "skipped" for r in linked):
                notes.append(f"{req} not run: all {len(linked)} linked test(s) skipped")
    for req, anomaly in (anomalies or {}).items():
        msg = f"{req} has open known anomaly {anomaly}"
        if release_candidate:
            reasons.append(msg + " (not allowed for a release)")
        else:
            notes.append(msg)
    return GateResult(passed=not reasons, counts=counts, reasons=reasons, notes=notes)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("junit_dir")
    parser.add_argument("--release-candidate", action="store_true")
    parser.add_argument("--requirements", default=str(REQUIREMENTS_FILE))
    args = parser.parse_args(argv)

    results = read_junit_dir(args.junit_dir)
    ids, anomalies = load_requirements(Path(args.requirements))
    gate = evaluate(results, ids, args.release_candidate, anomalies)

    mode = "RELEASE CANDIDATE" if args.release_candidate else "development"
    print(f"Quality gate ({mode})")
    print("  " + "  ".join(f"{k}: {v}" for k, v in gate.counts.items()))
    for n in gate.notes:
        print(f"  note: {n}")
    for r in gate.reasons:
        print(f"  FAIL: {r}")
    print(f"  RESULT: {'PASSED' if gate.passed else 'FAILED'}")

    out = Path(args.junit_dir).parent / "quality_gate.json"
    out.write_text(json.dumps({"mode": mode, **gate.__dict__}, indent=2))
    return 0 if gate.passed else 1


if __name__ == "__main__":
    sys.exit(main())
