import json

import pytest

import main
from autoreview import review as review_mod
from autoreview.llm import MissingAPIKeyError, get_llm, message_text
from autoreview.review import ReviewError, review_from_data, run_review, select_files
from tests.conftest import RoutingLLM, findings_json

SQLI = {"line": 5, "severity": "critical", "category": "security",
        "message": "SQL injection via string concatenation", "suggestion": "Use parameters."}


def analysis_by_file(messages):
    prompt = messages[1].content
    if "app/db.py" in prompt:
        return findings_json(SQLI, {"line": 40, "severity": "medium", "category": "bug",
                                    "message": "Not in the diff"})
    return findings_json()


def test_select_files_prefers_code_and_bigger_changes():
    files = [
        {"filename": "README.md", "additions": 500, "deletions": 0},
        {"filename": "a.py", "additions": 1, "deletions": 0},
        {"filename": "b.py", "additions": 50, "deletions": 5},
        {"filename": "c.py", "additions": 10, "deletions": 0},
    ]
    chosen, rest = select_files(files, 2)
    assert [f["filename"] for f in chosen] == ["b.py", "c.py"]
    assert [f["filename"] for f in rest] == ["README.md", "a.py"]
    assert select_files(files, 10) == (files, [])


def test_review_from_data_structured(pr_data):
    llm = RoutingLLM(analysis_by_file, summary="Fix the SQL injection before merging.")
    review = review_from_data(pr_data, llm, model="m1")
    assert review.verdict == "REQUEST_CHANGES"
    assert review.summary == "Fix the SQL injection before merging."
    assert review.files_reviewed == 2
    assert review.severity_counts == {"critical": 1, "high": 0, "medium": 1, "low": 0}
    assert review.model == "m1"
    assert review.files[0].verdict == "REQUEST_CHANGES"
    assert review.files[1].verdict == "APPROVE"


def test_review_from_data_clean_pr_approves(pr_data):
    review = review_from_data(pr_data, RoutingLLM(findings_json()))
    assert review.verdict == "APPROVE"
    assert review.findings == []


def test_review_from_data_file_limit_makes_review_incomplete(pr_data):
    review = review_from_data(pr_data, RoutingLLM(findings_json()), max_files=1)
    assert review.files_reviewed == 1
    assert review.verdict == "COMMENT"  # not everything was reviewed, so no approval
    assert review.skipped_files == ["README.md (over the 1-file limit)"]


def test_review_from_data_no_files_skips_summary_call(pr_data):
    pr_data["files"] = []
    llm = RoutingLLM(findings_json())
    review = review_from_data(pr_data, llm)
    assert llm.calls == []
    assert "No issues found in 0" in review.summary


def test_review_json_serialization(pr_data):
    review = review_from_data(pr_data, RoutingLLM(analysis_by_file))
    data = json.loads(review.model_dump_json())
    assert data["files_reviewed"] == 2
    assert data["severity_counts"]["critical"] == 1
    assert "patch" not in data["files"][0]


def test_run_review_fails_fast_without_key(monkeypatch):
    monkeypatch.setattr(review_mod, "fetch_pr_data", lambda *a, **k: pytest.fail("no fetch without key"))
    with pytest.raises(MissingAPIKeyError):
        run_review("https://github.com/octo/demo/pull/7")


def test_run_review_fetch_error(monkeypatch):
    monkeypatch.setattr(review_mod, "fetch_pr_data", lambda *a, **k: {"success": False, "error": "nope"})
    with pytest.raises(ReviewError, match="nope"):
        run_review("https://github.com/octo/demo/pull/7", llm=RoutingLLM(findings_json()))


def test_run_review_passes_token(monkeypatch, pr_data):
    seen = {}

    def fake_fetch(url, token):
        seen["args"] = (url, token)
        return pr_data

    monkeypatch.setattr(review_mod, "fetch_pr_data", fake_fetch)
    review = run_review("octo/demo#7", github_token="tok", llm=RoutingLLM(findings_json()))
    assert seen["args"] == ("octo/demo#7", "tok")
    assert review.pr_number == 7


def test_get_llm_is_lazy_and_cached(monkeypatch):
    with pytest.raises(MissingAPIKeyError):
        get_llm()
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_not_real")
    a = get_llm("openai/gpt-oss-120b")
    assert a is get_llm("openai/gpt-oss-120b")
    assert a.model_name == "openai/gpt-oss-120b"
    monkeypatch.setenv("AUTOREVIEW_MODEL", "llama-3.3-70b-versatile")
    assert get_llm().model_name == "llama-3.3-70b-versatile"


def test_message_text_variants():
    class M:
        content = [{"text": "a"}, "b"]

    assert message_text(M()) == "ab"
    assert message_text("plain") == "plain"


# ── main.review_pr_simple (backwards-compatible dict) ──
def test_review_pr_simple_with_fake_llm(monkeypatch, pr_data):
    monkeypatch.setattr(main, "fetch_pr_data", lambda pr_url, github_token: pr_data)
    llm = RoutingLLM(analysis_by_file, summary="Summary text.")
    result = main.review_pr_simple("https://github.com/octo/demo/pull/7", llm=llm)
    assert result["success"] is True
    assert result["error"] is None
    assert result["pr_data"].startswith("PR TITLE: Add user lookup")
    assert "## app/db.py" in result["analysis"]
    assert "[critical/security] line 5: SQL injection" in result["analysis"]
    assert result["verdict"].startswith("VERDICT: REQUEST_CHANGES")
    assert "Summary text." in result["verdict"]
    assert result["review"].verdict == "REQUEST_CHANGES"


def test_review_pr_simple_fetch_error(monkeypatch):
    monkeypatch.setattr(main, "fetch_pr_data", lambda **k: {"success": False, "error": "Invalid GitHub PR URL"})
    result = main.review_pr_simple("bad", llm=RoutingLLM(findings_json()))
    assert result == {"success": False, "error": "Invalid GitHub PR URL", "review": None}


def test_review_pr_simple_missing_key_returns_error():
    result = main.review_pr_simple("https://github.com/octo/demo/pull/7")
    assert result["success"] is False
    assert "GROQ_API_KEY" in result["error"]


def test_review_pr_simple_llm_errors_do_not_crash(monkeypatch, pr_data):
    monkeypatch.setattr(main, "fetch_pr_data", lambda **k: pr_data)

    class Broken:
        def invoke(self, messages):
            raise RuntimeError("groq down")

    result = main.review_pr_simple("https://github.com/octo/demo/pull/7", llm=Broken())
    assert result["success"] is True
    assert "ERROR analyzing this file: LLM error: groq down" in result["analysis"]
    assert result["review"].verdict == "COMMENT"
