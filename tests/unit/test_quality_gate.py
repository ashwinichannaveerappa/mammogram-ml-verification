"""Quality gate tests: each rule has a test that makes it fire."""
import json

import pytest

from mammo.quality_gate import evaluate, main
from mammo.reporting.results import TestResult, read_junit_dir

pytestmark = pytest.mark.req("REQ-051")


def case(name, outcome="passed", reqs=()):
    props = "".join(f'<property name="req" value="{r}"/>' for r in reqs)
    body = {"passed": "", "failed": '<failure message="boom"/>', "error": '<error message="crash"/>',
            "skipped": '<skipped message="later"/>',
            "xfailed": '<skipped type="pytest.xfail" message="ANOM-001"/>'}[outcome]
    return f'<testcase classname="tests.t" name="{name}"><properties>{props}</properties>{body}</testcase>'


def write_junit(folder, filename, *cases):
    folder.mkdir(exist_ok=True)
    (folder / filename).write_text(f'<testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>')
    return folder


def r(name, outcome="passed", reqs=()):
    return TestResult("tests.t", name, outcome, reqs=list(reqs))



def test_reader_gets_outcomes_and_requirement_ids(tmp_path):
    d = write_junit(tmp_path / "junit", "a.xml",
                    case("ok", reqs=["REQ-001"]), case("bad", "failed"), case("later", "skipped"))
    results = {x.name: x for x in read_junit_dir(d)}
    assert results["ok"].outcome == "passed" and results["ok"].reqs == ["REQ-001"]
    assert results["bad"].outcome == "failed" and results["bad"].message == "boom"
    assert results["later"].outcome == "skipped"


def test_reader_keeps_worst_outcome_for_duplicate_tests(tmp_path):
    d = tmp_path / "junit"
    write_junit(d, "all.xml", case("t", "passed"))
    write_junit(d, "unit.xml", case("t", "failed"))
    [only] = read_junit_dir(d)
    assert only.outcome == "failed"


def test_reader_rejects_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_junit_dir(tmp_path / "nope")



def test_gate_passes_when_all_tests_pass():
    gate = evaluate([r("a"), r("b")], None, release_candidate=False)
    assert gate.passed
    assert gate.counts == {"passed": 2, "failed": 0, "error": 0, "skipped": 0, "xfailed": 0}


def test_gate_fails_when_no_tests_ran():
    assert not evaluate([], None, release_candidate=False).passed


@pytest.mark.parametrize("outcome", ["failed", "error"])
def test_gate_fails_on_failure_or_error(outcome):
    gate = evaluate([r("a"), r("b", outcome)], None, release_candidate=False)
    assert not gate.passed
    assert "tests.t::b" in gate.reasons[0]


def test_skips_are_a_note_in_development_but_block_a_release():
    results = [r("a"), r("b", "skipped")]
    assert evaluate(results, None, release_candidate=False).passed
    assert not evaluate(results, None, release_candidate=True).passed


def test_gate_fails_when_a_requirement_has_no_test():
    gate = evaluate([r("a", reqs=["REQ-001"])], ["REQ-001", "REQ-002"], release_candidate=False)
    assert not gate.passed
    assert any("REQ-002 has no test" in x for x in gate.reasons)


def test_gate_fails_when_a_requirement_test_fails():
    gate = evaluate([r("a", "failed", reqs=["REQ-001"])], ["REQ-001"], release_candidate=False)
    assert any("REQ-001 not verified" in x for x in gate.reasons)


def test_release_fails_when_a_requirement_test_is_skipped():
    results = [r("a", reqs=["REQ-001"]), r("b", "skipped", reqs=["REQ-001"])]
    assert evaluate(results, ["REQ-001"], release_candidate=False).passed
    assert not evaluate(results, ["REQ-001"], release_candidate=True).passed


def test_missing_requirements_file_is_reported_not_hidden():
    gate = evaluate([r("a")], None, release_candidate=False)
    assert any("not checked" in n for n in gate.notes)



def test_cli_exit_codes_and_summary_file(tmp_path, capsys):
    d = write_junit(tmp_path / "junit", "a.xml", case("a", reqs=["REQ-001"]))
    reqs = tmp_path / "requirements.yaml"
    reqs.write_text("requirements:\n  - id: REQ-001\n")
    assert main([str(d), "--requirements", str(reqs)]) == 0
    assert "RESULT: PASSED" in capsys.readouterr().out
    summary = json.loads((tmp_path / "quality_gate.json").read_text())
    assert summary["passed"] is True

    write_junit(d, "b.xml", case("b", "failed"))
    assert main([str(d), "--requirements", str(reqs)]) == 1


def test_open_known_anomaly_is_a_note_in_development_but_blocks_a_release():
    results = [r("a", reqs=["REQ-001"])]
    anomalies = {"REQ-001": "ANOM-001"}
    dev = evaluate(results, ["REQ-001"], release_candidate=False, anomalies=anomalies)
    rc = evaluate(results, ["REQ-001"], release_candidate=True, anomalies=anomalies)
    assert dev.passed and any("ANOM-001" in n for n in dev.notes)
    assert not rc.passed and any("ANOM-001" in x for x in rc.reasons)


def test_requirement_with_only_skipped_tests_is_named_in_development():
    results = [r("a", "skipped", reqs=["REQ-021"]), r("b", "skipped", reqs=["REQ-021"])]
    dev = evaluate(results, ["REQ-021"], release_candidate=False)
    assert dev.passed
    assert any("REQ-021 not run" in n for n in dev.notes)


def test_reader_recognises_expected_failures(tmp_path):
    d = write_junit(tmp_path / "junit", "a.xml", case("anomaly", "xfailed", reqs=["REQ-014"]))
    [only] = read_junit_dir(d)
    assert only.outcome == "xfailed"


def test_expected_failure_is_a_note_in_development_but_blocks_a_release():
    results = [r("a", reqs=["REQ-001"]), r("b", "xfailed", reqs=["REQ-014"])]
    dev = evaluate(results, ["REQ-001", "REQ-014"], release_candidate=False)
    rc = evaluate(results, ["REQ-001", "REQ-014"], release_candidate=True)
    assert dev.passed and not any("REQ-014 not run" in n for n in dev.notes)
    assert not rc.passed and any("REQ-014 not verified" in x for x in rc.reasons)
