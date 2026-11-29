"""Shared pytest setup.

- Copies @pytest.mark.req ids into the JUnit XML and the Allure report.
- Adds the `check` fixture for expected vs actual checks.
- Missing features or model fail the test. Only robustness skips without the images.
"""
import html
from pathlib import Path

import allure
import pandas as pd
import pytest

from mammo.config import load_config
from mammo.evidence import Checker

# Allure "epic" = test layer (the tests/ sub-folder), "feature" = requirement.
LAYER_TITLES = {
    "unit": "1. Unit verification", "data": "2. Data verification", "performance": "3. Performance verification",
    "robustness": "4. Robustness verification", "regression": "5. Regression and reproducibility",
    "drift": "6. Drift monitoring",
}
SEVERITY = {5: allure.severity_level.BLOCKER, 4: allure.severity_level.CRITICAL,
            3: allure.severity_level.NORMAL, 2: allure.severity_level.MINOR, 1: allure.severity_level.TRIVIAL}


def _req_ids(item) -> list[str]:
    return [m.args[0] for m in item.iter_markers("req")]


def _title(item) -> str:
    doc = (item.function.__doc__ or "").strip()
    if doc:
        return doc.splitlines()[0].rstrip(".")
    name = item.originalname.removeprefix("test_").replace("_", " ")
    return name[:1].upper() + name[1:]


def _requirement_html(req_ids: list[str]) -> str:
    from mammo.validation import requirements, risks
    reqs, rsk, parts = requirements(), risks(), []
    for rid in req_ids:
        r = reqs.get(rid)
        if r is None:
            parts.append(f"<p><b>{rid}</b>: unknown requirement id</p>")
            continue
        acc = "".join(f"<li>{html.escape(k)} = {html.escape(str(v))}</li>" for k, v in r.get("acceptance", {}).items())
        linked = ", ".join(f"{x} ({html.escape(rsk[x]['hazard'])})" for x in r.get("risks", []) if x in rsk)
        anomaly = f"<p><b>Known anomaly:</b> {r['anomaly']}. This test is expected to fail.</p>" \
            if r.get("status") == "known_anomaly" else ""
        parts.append(f"<h4>{rid}: {html.escape(r['title'])}</h4><p>{html.escape(r['statement'])}</p>"
                     f"<p><b>Acceptance criteria</b></p><ul>{acc or '<li>see statement</li>'}</ul>"
                     f"<p><b>Linked risks:</b> {linked or 'none'}</p>{anomaly}")
    return "".join(parts)


def _label(item, label_type, value) -> None:
    item.add_marker(pytest.mark.allure_label(value, label_type=label_type))


def pytest_collection_modifyitems(items):
    """Attach requirement ids and Allure labels at collection, so skipped tests are grouped too."""
    from mammo.validation import requirements, risks
    reqs, rsk = requirements(), risks()
    for item in items:
        req_ids = _req_ids(item)
        for rid in req_ids:
            item.user_properties.append(("req", rid))
        layer = Path(str(item.fspath)).parent.name
        _label(item, "epic", LAYER_TITLES.get(layer, "Verification"))
        if req_ids:
            for rid in req_ids:
                _label(item, "feature", f"{rid} {reqs.get(rid, {}).get('title', '')}".strip())
                _label(item, "requirement", rid)
            worst = max((rsk[x]["severity"] for rid in req_ids for x in reqs.get(rid, {}).get("risks", [])
                         if x in rsk), default=3)
            _label(item, "severity", SEVERITY[worst])
            header = _requirement_html(req_ids)
        else:
            module = item.module.__name__.split(".")[-1].removeprefix("test_").replace("_", " ")
            _label(item, "feature", f"Supporting: {module}")
            _label(item, "severity", allure.severity_level.MINOR)
            header = ""
        doc = (item.function.__doc__ or "").strip()
        item._allure_header = header + (f"<h4>What this test does</h4><p>{html.escape(doc)}</p>" if doc else "")
        item.add_marker(pytest.mark.allure_description_html(item._allure_header))
        item.function.__allure_display_name__ = _title(item).replace("{", "{{").replace("}", "}}")


@pytest.fixture(autouse=True)
def _allure_evidence(request):
    """Show the checks of each test as an expected vs actual table."""
    item = request.node
    item._checker = Checker()
    yield
    if item._checker.checks:
        allure.dynamic.description_html(item._allure_header + item._checker.table_html())


@pytest.fixture
def check(request) -> Checker:
    """Record an acceptance check: check("what", actual, ">=", expected)."""
    return request.node._checker


@pytest.fixture(scope="session")
def cfg() -> dict:
    return load_config()


@pytest.fixture(scope="session")
def features(cfg) -> pd.DataFrame:
    path = Path(cfg["paths"]["features_csv"])
    if not path.exists():
        pytest.fail(f"Feature table missing: {path}. Run: make features")
    return pd.read_csv(path)


@pytest.fixture(scope="session")
def images(cfg) -> pd.DataFrame:
    path = Path(cfg["paths"]["images_csv"])
    if not path.exists():
        pytest.fail(f"Image table missing: {path}. Run: make features")
    return pd.read_csv(path)


@pytest.fixture(scope="session")
def model_under_test(cfg):
    from mammo.validation import ModelUnderTest
    try:
        return ModelUnderTest.load(cfg["paths"]["model_dir"])
    except FileNotFoundError as e:
        pytest.fail(str(e))


@pytest.fixture(scope="session")
def scored_test(features, model_under_test) -> pd.DataFrame:
    """Held-out test regions with the model's score."""
    test = features[features.split == "test"].reset_index(drop=True)
    return test.assign(score=model_under_test.score(test))


@pytest.fixture(scope="session")
def raw_images_dir(cfg) -> Path:
    folder = Path(cfg["paths"]["raw_dir"]) / cfg["dmid"]["images_dir"]
    if not folder.is_dir():
        pytest.skip(f"DMID images not available at {folder}. Run: make data")
    return folder
