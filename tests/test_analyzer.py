import json
from types import SimpleNamespace

import pytest

from autoreview.analyzer import (
    ParseError,
    analyze_file,
    analyze_files,
    derive_verdict,
    extract_json,
    fallback_summary,
    parse_json_response,
    parse_legacy_text,
    write_summary,
)
from autoreview.models import Finding, Review
from tests.conftest import SAMPLE_PATCH, FakeLLM, findings_json

FILE = {"filename": "app/db.py", "status": "modified", "additions": 5, "deletions": 2,
        "patch": SAMPLE_PATCH, "full_patch": SAMPLE_PATCH}

SQLI = {"line": 5, "severity": "critical", "category": "security",
        "message": "SQL injection: name is concatenated into the query.",
        "suggestion": "Use a parameterized query."}


# ── extract_json ──────────────────────────
def test_extract_json_bare():
    assert extract_json('{"a": 1}') == {"a": 1}


def test_extract_json_fenced_with_prose():
    text = 'Here is my review:\n```json\n{"verdict": "APPROVE", "findings": []}\n```\nThanks!'
    assert extract_json(text)["verdict"] == "APPROVE"


def test_extract_json_embedded_in_prose_without_fence():
    text = 'Sure. {"findings": [{"message": "x"}]} Hope that helps {not json}'
    assert extract_json(text) == {"findings": [{"message": "x"}]}


@pytest.mark.parametrize("text", ["", "   ", "no json here", "{broken: json"])
def test_extract_json_failure(text):
    with pytest.raises(ParseError):
        extract_json(text)


# ── parse_json_response ───────────────────
def test_parse_json_response_normalizes_fields():
    text = json.dumps({
        "verdict": "request changes",
        "summary": " Risky. ",
        "findings": [
            {"line": "L6", "severity": "Major", "type": "Vulnerability", "description": "concat SQL",
             "fix": "bind params"},
            {"line_number": "22-23", "priority": "nit", "category": "readability", "message": "rename y"},
            {"line": None, "severity": "weird", "category": "unknown-thing", "message": "general"},
        ],
    })
    verdict, summary, findings, dropped = parse_json_response(text, "app/db.py")
    assert verdict == "REQUEST_CHANGES"
    assert summary == "Risky."
    assert dropped == 0
    a, b, c = findings
    assert (a.file, a.line, a.severity, a.category, a.message, a.suggestion) == (
        "app/db.py", 6, "high", "security", "concat SQL", "bind params")
    assert (b.line, b.severity, b.category) == (22, "low", "style")
    assert (c.line, c.severity, c.category) == (None, "medium", "bug")


def test_parse_json_response_drops_invalid_findings():
    text = json.dumps({"findings": [{"message": ""}, 42, {"severity": "high"}, {"message": "ok", "line": 0}]})
    verdict, _, findings, dropped = parse_json_response(text, "f.py")
    assert verdict == "COMMENT"
    assert dropped == 3
    assert len(findings) == 1 and findings[0].line is None


def test_parse_json_response_accepts_top_level_list_and_strings():
    _, _, findings, _ = parse_json_response('[{"message": "a"}, "b"]', "f.py")
    assert [f.message for f in findings] == ["a", "b"]


def test_parse_json_response_ignores_model_file_field():
    _, _, findings, _ = parse_json_response('{"findings": [{"file": "other.py", "message": "x"}]}', "f.py")
    assert findings[0].file == "f.py"


def test_parse_json_response_rejects_unrelated_json():
    with pytest.raises(ParseError):
        parse_json_response('{"hello": "world"}', "f.py")
    with pytest.raises(ParseError):
        parse_json_response('{"findings": "none"}', "f.py")


def test_parse_json_response_verdict_only():
    verdict, _, findings, _ = parse_json_response('{"verdict": "APPROVE"}', "f.py")
    assert verdict == "APPROVE" and findings == []


# ── legacy text ───────────────────────────
LEGACY = """**BUGS:**
- 7: fetchone() result is not checked for None
- Line 12-14: off by one in loop

SECURITY:
- 6: SQL injection via string concatenation

STYLE:
- NONE

SUGGESTIONS:
- N/A: add type hints

VERDICT: REQUEST_CHANGES
SUMMARY: Needs a parameterized query.
"""


def test_parse_legacy_text():
    verdict, summary, findings = parse_legacy_text(LEGACY, "app/db.py")
    assert verdict == "REQUEST_CHANGES"
    assert summary == "Needs a parameterized query."
    got = [(f.line, f.category, f.severity, f.message) for f in findings]
    assert got == [
        (7, "bug", "high", "fetchone() result is not checked for None"),
        (12, "bug", "high", "off by one in loop"),
        (6, "security", "high", "SQL injection via string concatenation"),
        (None, "style", "low", "add type hints"),
    ]


def test_parse_legacy_text_all_none():
    text = "BUGS:\n- NONE\nSECURITY:\n- NONE\nSTYLE:\n- NONE\nVERDICT: APPROVE\nSUMMARY: Fine."
    verdict, summary, findings = parse_legacy_text(text, "f.py")
    assert (verdict, summary, findings) == ("APPROVE", "Fine.", [])


def test_parse_legacy_text_unstructured_raises():
    with pytest.raises(ParseError):
        parse_legacy_text("Looks good to me!", "f.py")


# ── verdict ───────────────────────────────
def _f(sev):
    return Finding(file="f.py", severity=sev, category="bug", message=sev)


@pytest.mark.parametrize("severities,incomplete,expected", [
    ([], False, "APPROVE"),
    ([], True, "COMMENT"),
    (["low"], False, "COMMENT"),
    (["medium", "low"], False, "COMMENT"),
    (["high"], False, "REQUEST_CHANGES"),
    (["low", "critical"], True, "REQUEST_CHANGES"),
])
def test_derive_verdict(severities, incomplete, expected):
    assert derive_verdict([_f(s) for s in severities], incomplete=incomplete) == expected


# ── analyze_file ──────────────────────────
def test_analyze_file_json_path_sends_annotated_diff():
    llm = FakeLLM(findings_json(SQLI, {"line": 23, "severity": "low", "category": "style", "message": "unused y"}))
    fr = analyze_file(FILE, llm)
    assert fr.parse_mode == "json"
    assert fr.verdict == "REQUEST_CHANGES"
    assert [f.severity for f in fr.findings] == ["critical", "low"]  # sorted most severe first
    assert fr.patch == SAMPLE_PATCH
    prompt = llm.calls[0][1].content
    assert "File: app/db.py (modified) +5/-2" in prompt
    assert "    5 +     query = " in prompt  # new-file line numbers in the left column
    assert len(llm.calls) == 1


def test_analyze_file_model_verdict_does_not_override_findings():
    llm = FakeLLM(findings_json({"line": 3, "severity": "low", "category": "style", "message": "nit"},
                                verdict="REQUEST_CHANGES"))
    assert analyze_file(FILE, llm).verdict == "COMMENT"


def test_analyze_file_falls_back_to_legacy_text_in_same_answer():
    llm = FakeLLM(LEGACY)
    fr = analyze_file(FILE, llm)
    assert fr.parse_mode == "text"
    assert len(fr.findings) == 4
    assert fr.raw == LEGACY
    assert len(llm.calls) == 1


def test_analyze_file_retries_with_legacy_prompt():
    llm = FakeLLM("I think the code is mostly fine but ...", LEGACY)
    fr = analyze_file(FILE, llm)
    assert fr.parse_mode == "text"
    assert fr.verdict == "REQUEST_CHANGES"
    assert len(llm.calls) == 2
    assert "EXACTLY this format" in llm.calls[1][0].content


def test_analyze_file_unparseable_twice_keeps_raw_text():
    llm = FakeLLM("rambling", "still rambling")
    fr = analyze_file(FILE, llm)
    assert fr.parse_mode == "text"
    assert fr.findings == []
    assert fr.raw == "still rambling"
    assert fr.verdict == "COMMENT"


def test_analyze_file_llm_error_never_raises():
    fr = analyze_file(FILE, FakeLLM(RuntimeError("rate limited")))
    assert fr.parse_mode == "error"
    assert "rate limited" in fr.error
    assert fr.verdict == "COMMENT"


def test_analyze_file_handles_list_content():
    class ListLLM:
        def invoke(self, messages):
            return SimpleNamespace(content=[{"type": "text", "text": findings_json(SQLI)}])

    fr = analyze_file(FILE, ListLLM())
    assert fr.parse_mode == "json" and fr.findings[0].line == 5


def test_analyze_files_keeps_order_and_reports_progress():
    files = [dict(FILE, filename=f"f{i}.py") for i in range(5)]
    seen = []
    out = analyze_files(files, FakeLLM(findings_json()), concurrency=3,
                        progress=lambda name, done, total: seen.append((done, total)))
    assert [r.file for r in out] == [f"f{i}.py" for i in range(5)]
    assert sorted(seen) == [(i, 5) for i in range(1, 6)]
    assert analyze_files([], FakeLLM()) == []


# ── summary ───────────────────────────────
def test_write_summary_uses_llm_and_falls_back():
    review = Review(pr_url="u", pr_title="T", files=[])
    assert write_summary(review, FakeLLM("A short summary.")) == "A short summary."
    assert write_summary(review, FakeLLM(RuntimeError("down"))) == fallback_summary(review)
    assert write_summary(review, FakeLLM("   ")) == fallback_summary(review)
