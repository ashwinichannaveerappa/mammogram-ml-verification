"""Record test checks as expected vs actual evidence in the Allure report.

Each check becomes a step, for example:
    Region sensitivity: expected >= 0.75, actual 0.798 -> PASS
"""
import html
import operator
from dataclasses import dataclass, field

import allure
import numpy as np
import pandas as pd

OPS = {
    ">=": operator.ge, "<=": operator.le, "==": operator.eq,
    ">": operator.gt, "<": operator.lt, "!=": operator.ne,
    "in": lambda a, b: a in b, "subset of": lambda a, b: set(a) <= set(b),
}


def fmt(value) -> str:
    if isinstance(value, bool | np.bool_):
        return str(bool(value))
    if isinstance(value, int | np.integer):
        return str(int(value))
    if isinstance(value, float | np.floating):
        v = float(value)
        return "0" if v == 0 else f"{v:.4g}" if abs(v) < 1e4 else f"{v:.3e}"
    if isinstance(value, set | frozenset):
        return "{" + ", ".join(sorted(map(str, value))) + "}"
    text = str(value)
    return text if len(text) <= 80 else text[:77] + "..."


@dataclass
class Check:
    what: str
    expected: str
    actual: str
    passed: bool


@dataclass
class Checker:
    """Collects the checks of one test. Use through the `check` fixture."""
    checks: list[Check] = field(default_factory=list)

    def __call__(self, what: str, actual, op: str, expected, detail: str = "") -> None:
        if op not in OPS:
            raise ValueError(f"Unknown comparison {op!r}")
        ok = bool(OPS[op](actual, expected))
        exp, act = f"{op} {fmt(expected)}", fmt(actual)
        self.checks.append(Check(what, exp, act, ok))
        title = f"{what}: expected {exp}, actual {act} -> {'PASS' if ok else 'FAIL'}"
        with allure.step(title):
            if not ok:
                raise AssertionError(title + (f"\n{detail}" if detail else ""))

    def info(self, what: str, actual) -> None:
        """Record a measured value that gives context but is not an acceptance criterion."""
        self.checks.append(Check(what, "context only", fmt(actual), True))
        with allure.step(f"{what}: {fmt(actual)} (context, not a criterion)"):
            pass

    def table_html(self) -> str:
        if not self.checks:
            return ""
        rows = "".join(
            f"<tr><td>{html.escape(c.what)}</td><td>{html.escape(c.expected)}</td>"
            f"<td>{html.escape(c.actual)}</td>"
            f"<td style='color:{'#2e7d32' if c.passed else '#c62828'};font-weight:600'>"
            f"{'INFO' if c.expected == 'context only' else 'PASS' if c.passed else 'FAIL'}</td></tr>"
            for c in self.checks)
        return ("<h4>Expected vs actual</h4><table style='border-collapse:collapse' border='1' cellpadding='4'>"
                "<tr><th>Check</th><th>Expected</th><th>Actual</th><th>Result</th></tr>" + rows + "</table>")


def attach_table(name: str, df: pd.DataFrame, float_format: str = "{:.4g}") -> None:
    """Attach a DataFrame as a readable HTML table."""
    shown = df.copy()
    for c in shown.select_dtypes("number").columns:
        if pd.api.types.is_float_dtype(shown[c]):
            shown[c] = shown[c].map(lambda v: float_format.format(v))
    allure.attach(shown.to_html(index=False, border=1), name=name, attachment_type=allure.attachment_type.HTML)


def attach_json(name: str, text: str) -> None:
    allure.attach(text, name=name, attachment_type=allure.attachment_type.JSON)
