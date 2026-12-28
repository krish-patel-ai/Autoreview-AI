import json

import pytest

from autoreview.diff_utils import parse_patch
from autoreview.models import Finding
from eval import run as eval_run
from eval.dataset import Case, LabeledBug, load_cases
from eval.metrics import aggregate, finding_matches, match_bugs, score_case, to_markdown
from tests.conftest import FakeLLM, findings_json

SQLI = LabeledBug(line=14, category="security", severity="critical", label="SQL injection",
                  keywords=["sql", "injection"])


def F(line, category="bug", severity="medium", message="something", suggestion=""):
    return Finding(file="f.py", line=line, category=category, severity=severity, message=message,
                   suggestion=suggestion)


# ── dataset ───────────────────────────────
def test_cases_are_well_formed():
    cases = load_cases()
    assert len(cases) >= 12
    assert sum(1 for c in cases if c.clean) >= 3
    assert len({c.id for c in cases}) == len(cases)
    for case in cases:
        lines = parse_patch(case.patch)
        assert lines.hunks, case.id
        for _old_start, _old_len, new_start, new_len in lines.hunks:
            in_hunk_new = {n for n in lines.commentable if new_start <= n < new_start + new_len}
            assert len(in_hunk_new) == new_len, case.id  # hunk header counts are consistent
        for bug in case.bugs:
            assert bug.line in lines.added, (case.id, bug.label)  # planted on an added line
            assert bug.category in ("bug", "security", "performance", "style")
            assert bug.severity in ("critical", "high", "medium", "low")
            assert bug.keywords


def test_load_cases_filter():
    assert [c.id for c in load_cases(only=["sql_injection"])] == ["sql_injection"]


def test_case_as_file():
    case = load_cases(only=["sql_injection"])[0]
    f = case.as_file()
    assert f["filename"] == "app/users.py" and f["additions"] > 0 and f["patch"] == case.patch


# ── matching ──────────────────────────────
@pytest.mark.parametrize("finding,expected", [
    (F(14, "security"), True),                                   # exact line, same category
    (F(16, "security"), True),                                   # +2 lines
    (F(12, "security"), True),                                   # -2 lines
    (F(17, "security"), False),                                  # 3 lines away
    (F(14, "bug", message="Possible SQL Injection here"), True),  # keyword match, other category
    (F(13, "style", suggestion="use parameterized SQL"), True),  # keyword in suggestion
    (F(14, "bug", message="unused variable"), False),            # neither category nor keyword
    (F(None, "security"), False),                                # no line
])
def test_finding_matches(finding, expected):
    assert finding_matches(SQLI, finding) is expected


def test_tolerance_parameter():
    assert finding_matches(SQLI, F(18, "security"), tolerance=4)
    assert not finding_matches(SQLI, F(15, "security"), tolerance=0)


def test_match_bugs_is_one_to_one_and_prefers_closest():
    bugs = [LabeledBug(10, "bug", "high", "a", []), LabeledBug(11, "bug", "high", "b", [])]
    one_finding = [F(10, "bug", "high")]
    assert match_bugs(bugs, one_finding) == {0: 0}
    two = [F(12, "bug", "low"), F(11, "bug", "high")]
    assert match_bugs(bugs, two) == {0: 1, 1: 0}


# ── scoring ───────────────────────────────
def test_score_buggy_case():
    case = Case(id="c", filename="f.py", patch="", bugs=[
        SQLI, LabeledBug(line=30, category="bug", severity="medium", label="leak", keywords=["close"])])
    findings = [F(15, "security", "high", "SQL injection"), F(3, "style", "low", "naming")]
    r = score_case(case, findings, latency_s=1.23456)
    assert r["caught"] == 1 and r["missed"] == ["leak"]
    assert r["matched_findings"] == 1 and r["unmatched_findings"] == 1
    assert r["severity_exact"] == 0 and r["severity_within_one"] == 1
    assert r["latency_s"] == 1.235


def test_score_clean_case():
    case = Case(id="clean", filename="f.py", patch="")
    r = score_case(case, [F(3, severity="low"), F(4, severity="high")], latency_s=0.5)
    assert r["clean"] and r["bugs"] == 0 and r["caught"] == 0
    assert r["findings"] == 2 and r["medium_plus_findings"] == 1


def test_aggregate():
    buggy = Case(id="b", filename="f.py", patch="", bugs=[SQLI])
    clean1 = Case(id="c1", filename="f.py", patch="")
    clean2 = Case(id="c2", filename="f.py", patch="")
    results = [
        score_case(buggy, [F(14, "security", "critical")], 2.0),
        score_case(clean1, [F(1, severity="low")], 1.0),
        score_case(clean2, [], 3.0),
        score_case(Case(id="e", filename="f.py", patch="", bugs=[SQLI]), [], 9.0, error="LLM error: x"),
    ]
    s = aggregate(results)
    assert s["labelled_bugs"] == 2 and s["caught"] == 1 and s["catch_rate"] == 0.5
    assert s["findings"] == 2 and s["precision"] == 0.5
    assert s["clean_findings"] == 1 and s["clean_medium_plus_findings"] == 0 and s["clean_flagged_rate"] == 0.0
    assert s["severity_agreement"] == 1.0
    assert s["latency_mean_s"] == 2.0 and s["latency_max_s"] == 3.0  # errored case excluded
    assert s["errors"] == 1


def test_aggregate_empty_is_safe():
    s = aggregate([])
    assert s["catch_rate"] is None and s["latency_mean_s"] is None


# ── runner (fake model, no network) ───────
def test_run_eval_with_fake_llm_writes_reports(tmp_path):
    cases = load_cases(only=["sql_injection", "clean_refactor"])
    sqli_line = cases[0].bugs[0].line

    def answer(messages):
        if "app/users.py" in messages[1].content:
            return findings_json({"line": sqli_line, "severity": "critical", "category": "security",
                                  "message": "SQL injection"})
        return findings_json()

    report = eval_run.run_eval(cases, FakeLLM(answer), model="fake/model", log=lambda *_: None)
    assert report["summary"]["catch_rate"] == 1.0
    assert report["summary"]["precision"] == 1.0
    assert report["summary"]["clean_flagged_rate"] == 0.0
    json_path, md_path = eval_run.write_report(report, tmp_path)
    assert json.loads(json_path.read_text())["meta"]["model"] == "fake/model"
    md = md_path.read_text()
    assert "| Catch rate | 100% (1/1) |" in md and "| clean_refactor | 0 | 0 | 0 | (clean) |" in md


def test_eval_cli_needs_key(capsys):
    assert eval_run.main(["--cases", "sql_injection"]) == 2
    assert "GROQ_API_KEY" in capsys.readouterr().err


def test_markdown_handles_missing_values():
    md = to_markdown(aggregate([]), [], {"model": "m"})
    assert "| Catch rate | - (0/0) |" in md
