"""Agent-mode tools. Importing tools/main must work with no API keys set."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import main
import tools
from tests.conftest import SAMPLE_PATCH, FakeLLM, findings_json


def test_modules_import_without_keys():
    # conftest removed GROQ_API_KEY; nothing should have been built at import time
    assert not hasattr(main, "agent_executor")
    assert not hasattr(tools, "llm")
    assert main.get_agent_executor.cache_info().currsize == 0


def test_parse_inline_comment_input():
    c = tools.parse_inline_comment_input("octo| demo |7|abc123|src/a.py|L42|Use a | pipe safely")
    assert c == {"owner": "octo", "repo": "demo", "pr_number": 7, "commit_sha": "abc123",
                 "filename": "src/a.py", "line": 42, "body": "Use a | pipe safely"}


@pytest.mark.parametrize("bad,msg", [
    ("octo|demo|7|sha|file|12", "Need format"),
    ("octo|demo|seven|sha|file|12|x", "integers"),
    ("octo|demo|7|sha|file|twelve|x", "integers"),
    ("octo|demo|7|sha|file|12|   ", "empty"),
])
def test_parse_inline_comment_input_errors(bad, msg):
    with pytest.raises(ValueError, match=msg):
        tools.parse_inline_comment_input(bad)


@pytest.mark.parametrize("event,expected", [
    ("APPROVE", "APPROVE"),
    ("request_changes", "REQUEST_CHANGES"),
    ("Request Changes", "REQUEST_CHANGES"),
    ("COMMENT", "COMMENT"),
    ("LGTM", "COMMENT"),
    ("", "COMMENT"),
])
def test_parse_overall_review_input_event_fallback(event, expected):
    r = tools.parse_overall_review_input(f"octo|demo|#7|{event}|Body with | pipe")
    assert r["event"] == expected
    assert r["pr_number"] == 7
    assert r["body"] == "Body with | pipe"


def test_parse_overall_review_input_errors():
    with pytest.raises(ValueError):
        tools.parse_overall_review_input("octo|demo|7")
    with pytest.raises(ValueError):
        tools.parse_overall_review_input("octo|demo|x|APPROVE|b")


def test_post_tools_without_token():
    assert tools.post_inline_comment.invoke("o|r|1|sha|f.py|3|hi") == "ERROR: GitHub token required to post comments"
    assert tools.post_overall_review.invoke("o|r|1|APPROVE|ok") == "Review NOT posted (GitHub token missing)"
    assert tools.post_inline_comment.invoke("bad").startswith("ERROR: Need format")


def _github(monkeypatch):
    pr = MagicMock()
    pr.create_review.return_value = SimpleNamespace(html_url="u")
    repo = MagicMock()
    repo.get_pull.return_value = pr
    client = MagicMock()
    client.get_repo.return_value = repo
    monkeypatch.setattr(tools, "get_github_client", lambda *a: client)
    return pr, repo


def test_inline_comments_are_queued_and_posted_as_one_review(monkeypatch, pr_data):
    monkeypatch.setenv("GITHUB_TOKEN", "tok")
    monkeypatch.setattr(tools, "fetch_pr_data", lambda url: pr_data)
    pr, repo = _github(monkeypatch)

    handle = tools.start_session()
    try:
        out = tools.fetch_pr_diff.invoke("https://github.com/octo/demo/pull/7")
        assert "    5 +     query = " in out  # annotated with new-file line numbers
        r1 = tools.post_inline_comment.invoke("octo|demo|7|abc1234def5678|app/db.py|5|SQL injection")
        r2 = tools.post_inline_comment.invoke("octo|demo|7|abc1234def5678|app/db.py|5|SQL injection")
        r3 = tools.post_inline_comment.invoke("octo|demo|7|abc1234def5678|app/db.py|15|Outside the diff")
        assert r1.startswith("Queued") and r2.startswith("Duplicate") and "not part of the diff" in r3
        pr.create_review_comment.assert_not_called()

        result = tools.post_overall_review.invoke("octo|demo|7|SHIP_IT|Needs work")
    finally:
        tools.end_session(handle)

    assert result == "Overall review posted: COMMENT with 1 inline comment(s)"
    pr.create_review.assert_called_once()
    kwargs = pr.create_review.call_args.kwargs
    assert kwargs["event"] == "COMMENT"  # unknown event fell back to COMMENT
    assert kwargs["comments"] == [{"path": "app/db.py", "line": 5, "side": "RIGHT", "body": "SQL injection"}]
    assert "Needs work" in kwargs["body"] and "line 15: Outside the diff" in kwargs["body"]
    repo.get_commit.assert_called_once_with("abc1234def5678")


def test_inline_comment_without_session_posts_directly(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "tok")
    pr, _ = _github(monkeypatch)
    out = tools.post_inline_comment.invoke("octo|demo|7|sha|a.py|3|hello")
    assert out == "Comment posted on a.py line 3"
    assert pr.create_review_comment.call_args.kwargs["line"] == 3


def test_analyze_diff_tool_returns_structured_json(monkeypatch):
    llm = FakeLLM(findings_json({"line": 5, "severity": "high", "category": "security", "message": "sqli"}))
    monkeypatch.setattr(tools, "get_llm", lambda: llm)
    out = json.loads(tools.analyze_diff.invoke(f"--- app/db.py (modified) +5/-2 ---\n{SAMPLE_PATCH}"))
    assert out["file"] == "app/db.py"
    assert out["verdict"] == "REQUEST_CHANGES"
    assert out["findings"][0]["line"] == 5
    assert SAMPLE_PATCH.splitlines()[0] in llm.calls[0][1].content


def test_analyze_diff_tool_without_key():
    assert tools.analyze_diff.invoke("--- a.py ---\n+x").startswith("ERROR analyzing diff: GROQ_API_KEY")


def test_review_pr_uses_given_executor_and_cleans_up(monkeypatch):
    seen = {}

    class Exec:
        def invoke(self, inputs):
            seen["token"] = tools.resolve_token()
            seen["session"] = tools.current_session()
            return {"output": "done"}

    result = main.review_pr("https://github.com/octo/demo/pull/7", github_token="tok", executor=Exec())
    assert result == {"success": True, "pr_url": "https://github.com/octo/demo/pull/7", "review": "done",
                      "error": None}
    assert seen["token"] == "tok" and seen["session"] is not None
    assert tools.resolve_token() is None and tools.current_session() is None


def test_review_pr_reports_errors():
    class Exec:
        def invoke(self, inputs):
            raise RuntimeError("boom")

    result = main.review_pr("https://github.com/octo/demo/pull/7", executor=Exec())
    assert result["success"] is False and result["error"] == "boom"
