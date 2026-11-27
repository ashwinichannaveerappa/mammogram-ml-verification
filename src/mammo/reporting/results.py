"""Read the pytest JUnit XML files, with the requirement ids of each test."""
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree as ET

# Worst outcome wins when the same test appears in more than one file.
SEVERITY = {"passed": 0, "xfailed": 1, "skipped": 2, "failed": 3, "error": 4}


@dataclass
class TestResult:
    __test__ = False          # tell pytest this is not a test class

    classname: str
    name: str
    outcome: str              # passed, failed, error, skipped, or xfailed (expected failure of a known anomaly)
    message: str = ""
    reqs: list[str] = field(default_factory=list)

    @property
    def test_id(self) -> str:
        return f"{self.classname}::{self.name}"


def _outcome(case: ET.Element) -> tuple[str, str]:
    for tag in ("error", "failure", "skipped"):
        el = case.find(tag)
        if el is not None:
            outcome = {"failure": "failed"}.get(tag, tag)
            if tag == "skipped" and el.get("type") == "pytest.xfail":
                outcome = "xfailed"      # pytest writes expected failures as skipped with this type
            return outcome, (el.get("message") or el.text or "").strip()
    return "passed", ""


def read_junit_dir(directory: Path | str) -> list[TestResult]:
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"No JUnit results folder at {directory}")
    by_id: dict[str, TestResult] = {}
    for path in sorted(directory.glob("*.xml")):
        root = ET.parse(path).getroot()
        for case in root.iter("testcase"):
            outcome, message = _outcome(case)
            reqs = [p.get("value") for p in case.iter("property") if p.get("name") == "req"]
            r = TestResult(case.get("classname", ""), case.get("name", ""), outcome, message, sorted(set(reqs)))
            old = by_id.get(r.test_id)
            if old is None or SEVERITY[r.outcome] > SEVERITY[old.outcome]:
                by_id[r.test_id] = r
    return list(by_id.values())
