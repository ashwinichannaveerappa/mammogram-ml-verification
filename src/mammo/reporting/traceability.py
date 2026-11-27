"""Generate the traceability matrix, risk table and model card from the test results.

Usage: python -m mammo.reporting.traceability
"""
import json
from datetime import UTC, datetime
from pathlib import Path

from mammo.config import PROJECT_ROOT, load_config
from mammo.reporting.model_card import write_model_card
from mammo.reporting.results import TestResult, read_junit_dir
from mammo.validation import known_anomalies, requirements, risks

DOCS = PROJECT_ROOT / "docs"


def requirement_status(req: dict, linked: list[TestResult]) -> str:
    if not linked:
        return "NOT TESTED"
    outcomes = {r.outcome for r in linked}
    if outcomes & {"failed", "error"}:
        return "FAIL"
    if req.get("status") == "known_anomaly" or "xfailed" in outcomes:
        return f"KNOWN ANOMALY ({req.get('anomaly', 'not recorded')})"
    if outcomes == {"skipped"}:
        return "NOT RUN"
    if "skipped" in outcomes:
        return "PASS (some skipped)"
    return "PASS"


def risk_level(s: int, p: int) -> str:
    v = s * p
    return f"{v} ({'acceptable' if v < 8 else 'review' if v < 15 else 'unacceptable'})"


def build(results: list[TestResult]) -> dict:
    reqs, rows = requirements(), []
    for rid, req in reqs.items():
        linked = sorted((r for r in results if rid in r.reqs), key=lambda r: r.test_id)
        rows.append(dict(id=rid, category=req["category"], title=req["title"], acceptance=req.get("acceptance", {}),
                         risks=req.get("risks", []), status=requirement_status(req, linked),
                         tests=[dict(id=r.test_id, outcome=r.outcome) for r in linked]))
    unlinked = sorted(r.test_id for r in results if r.reqs and not set(r.reqs) & set(reqs))
    return dict(requirements=rows, tests_with_unknown_requirement=unlinked,
                tests_total=len(results), tests_linked=sum(1 for r in results if r.reqs))


def short(test_id: str) -> str:
    """tests.performance.test_performance::test_region_roc_auc -> performance::test_region_roc_auc"""
    module, name = test_id.split("::", 1)
    parts = module.split(".")
    return f"{parts[1] if len(parts) > 2 else module}::{name}"


def write_matrix(trace: dict, stamp: str) -> Path:
    lines = [
        "# Traceability matrix", "",
        f"Generated {stamp} from `validation/requirements.yaml` and the JUnit results. Do not edit by hand.", "",
        f"{trace['tests_linked']} of {trace['tests_total']} tests are linked to a requirement. "
        "The rest are supporting unit tests.", "",
        "| Requirement | Category | Title | Acceptance | Risks | Tests | Status |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in trace["requirements"]:
        acc = ", ".join(f"{k}={v}" for k, v in r["acceptance"].items()) or "see statement"
        tests = "<br>".join(f"`{short(t['id'])}` {t['outcome']}" for t in r["tests"]) or "none"
        lines.append(f"| {r['id']} | {r['category']} | {r['title']} | {acc} | {', '.join(r['risks'])} "
                     f"| {tests} | **{r['status']}** |")
    if trace["tests_with_unknown_requirement"]:
        lines += ["", "Tests linked to an unknown requirement id:", ""]
        lines += [f"- `{t}`" for t in trace["tests_with_unknown_requirement"]]
    anomalies = known_anomalies()
    if anomalies:
        lines += ["", "## Known anomalies", ""]
        for a in anomalies.values():
            lines += [f"**{a['id']}** ({a['requirement']}): {a['description']}", "",
                      f"Impact: {a['impact']} Planned action: {a['planned_action']}", ""]
    path = DOCS / "traceability_matrix.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def write_risk_table(trace: dict, stamp: str) -> Path:
    status = {r["id"]: r["status"] for r in trace["requirements"]}
    lines = [
        "# Risk table (ISO 14971 style)", "",
        f"Generated {stamp} from `validation/risks.yaml` and the test results. Not a compliant risk management file.",
        "", "Severity and probability are on a 1 to 5 scale. Risk level = S x P: below 8 acceptable, "
        "8 to 14 review, 15 and above unacceptable.", "",
        "| Risk | Hazard | Harm | Causes | S | Before | After | Mitigations | Verified by |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in risks().values():
        verified = "<br>".join(f"{q}: {status.get(q, 'unknown requirement')}" for q in r["requirements"])
        mitig = r["mitigations"] + (f" Residual: {r['residual']}" if r.get("residual") else "")
        lines.append(f"| {r['id']} | {r['hazard']} | {r['harm']} | {r['causes']} | {r['severity']} "
                     f"| {risk_level(r['severity'], r['p_before'])} | {risk_level(r['severity'], r['p_after'])} "
                     f"| {mitig} | {verified} |")
    path = DOCS / "risk_table.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def main() -> None:
    cfg = load_config()
    report_dir = Path(cfg["paths"]["report_dir"])
    results = read_junit_dir(report_dir / "junit")
    trace = build(results)
    DOCS.mkdir(exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    (report_dir / "traceability.json").write_text(json.dumps(trace, indent=2))
    paths = [write_matrix(trace, stamp), write_risk_table(trace, stamp), write_model_card(cfg, trace, stamp)]
    for p in paths:
        print(f"Wrote {p.relative_to(PROJECT_ROOT)}")
    for r in trace["requirements"]:
        print(f"  {r['id']}  {r['status']}")


if __name__ == "__main__":
    main()
