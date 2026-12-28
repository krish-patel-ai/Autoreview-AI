"""GitHub Actions integration (event payload, job summary, outputs) and the CLI."""

import json

import pytest

from autoreview import actions, cli
from autoreview.models import FileReview, Finding, Review
from autoreview.posting import PostResult
from autoreview.report import step_summary_markdown, to_json, to_markdown


def sample_review(findings=None, verdict="REQUEST_CHANGES"):
    if findings is None:
        findings = [
            Finding(file="app/db.py", line=5, severity="critical", category="security",
                    message="SQL injection | string concat", suggestion="Use bound parameters"),
            Finding(file="app/db.py", line=None, severity="low", category="style", message="Add docstring"),
        ]
    return Review(
        pr_url="https://github.com/octo/demo/pull/7", owner="octo", repo="demo", pr_number=7,
        pr_title="Add user lookup", head_branch="feat", base_branch="main", head_sha="abc1234",
        additions=6, deletions=2, total_files=3, verdict=verdict, summary="Fix the injection.",
        files=[FileReview(file="app/db.py", findings=findings, summary="Risky."),
               FileReview(file="broken.py", parse_mode="error", error="LLM error: timeout")],
        skipped_files=["logo.png (no textual diff)"],
    )


# ── event payload ─────────────────────────
def test_pr_url_from_pull_request_event():
    event = {"pull_request": {"number": 7, "html_url": "https://github.com/octo/demo/pull/7"}}
    assert actions.pr_url_from_event(event) == "https://github.com/octo/demo/pull/7"


def test_pr_url_from_event_without_html_url_uses_repository():
    event = {"number": 9, "pull_request": {"number": 9}, "repository": {"full_name": "octo/demo"}}
    assert actions.pr_url_from_event(event) == "https://github.com/octo/demo/pull/9"
    assert actions.pr_url_from_event(event, "other/repo", "https://ghe.local/") == "https://ghe.local/other/repo/pull/9"


def test_pr_url_from_issue_comment_on_pr():
    event = {"issue": {"number": 3, "pull_request": {"url": "x"}}, "repository": {"full_name": "octo/demo"}}
    assert actions.pr_url_from_event(event) == "https://github.com/octo/demo/pull/3"


@pytest.mark.parametrize("event", [
    {"ref": "refs/heads/main", "commits": []},                      # push event
    {"issue": {"number": 3}, "repository": {"full_name": "o/r"}},   # comment on a plain issue
    {"pull_request": {"number": 1}},                                # no repository known
])
def test_pr_url_from_non_pr_events(event):
    assert actions.pr_url_from_event(event) is None


def test_pr_url_from_env(tmp_path):
    path = tmp_path / "event.json"
    path.write_text(json.dumps({"pull_request": {"number": 12}}))
    env = {"GITHUB_EVENT_PATH": str(path), "GITHUB_REPOSITORY": "octo/demo",
           "GITHUB_SERVER_URL": "https://github.com"}
    assert actions.pr_url_from_env(env) == "https://github.com/octo/demo/pull/12"
    assert actions.pr_url_from_env({}) is None
    assert actions.pr_url_from_env({"GITHUB_EVENT_PATH": str(tmp_path / "missing.json")}) is None
    path.write_text("not json")
    assert actions.pr_url_from_env(env) is None


def test_write_step_summary_and_outputs(tmp_path):
    summary, output = tmp_path / "summary.md", tmp_path / "output.txt"
    env = {"GITHUB_STEP_SUMMARY": str(summary), "GITHUB_OUTPUT": str(output)}
    assert actions.write_step_summary("# hi", env) is True
    assert actions.write_step_summary("more\n", env) is True
    assert summary.read_text() == "# hi\nmore\n"
    actions.set_outputs({"verdict": "COMMENT", "notes": "a\nb"}, env)
    text = output.read_text()
    assert "verdict=COMMENT\n" in text
    assert text.count("notes<<EOF_") == 1 and "\na\nb\n" in text
    assert actions.write_step_summary("x", {}) is False
    assert actions.set_outputs({"a": 1}, {}) is False


@pytest.mark.parametrize("severities,fail_on,expected", [
    (["critical"], "none", False),
    (["high"], "high", True),
    (["critical"], "high", True),
    (["medium", "low"], "high", False),
    (["high"], "critical", False),
    (["critical"], "critical", True),
])
def test_should_fail(severities, fail_on, expected):
    findings = [Finding(file="f", severity=s, category="bug", message=s) for s in severities]
    assert actions.should_fail(sample_review(findings), fail_on) is expected


# ── rendering ─────────────────────────────
def test_step_summary_rendering():
    md = step_summary_markdown(sample_review(), post_note="Posted a REQUEST_CHANGES review.")
    assert md.startswith("## AutoReview AI: Request changes")
    assert "| 1 | 0 | 0 | 1 | 2 of 3 |" in md
    assert "| Severity | Category | File | Line | Finding | Suggestion |" in md
    assert "| critical | security | `app/db.py` | 5 | SQL injection \\| string concat | Use bound parameters |" in md
    assert "| low | style | `app/db.py` | - | Add docstring | - |" in md
    assert "`broken.py`: LLM error: timeout" in md
    assert "<details><summary>Not reviewed (1)</summary>" in md
    assert md.rstrip().endswith("_Posted a REQUEST_CHANGES review._")


def test_step_summary_without_findings():
    md = step_summary_markdown(sample_review(findings=[], verdict="APPROVE"))
    assert "## AutoReview AI: Approve" in md and "_No findings._" in md


def test_markdown_and_json_reports():
    review = sample_review()
    md = to_markdown(review)
    assert md.startswith("# AutoReview: Add user lookup")
    assert "**Verdict:** Request changes (`REQUEST_CHANGES`)" in md
    assert "### `app/db.py`" in md and "- **critical** · security · line 5" in md
    assert "> Analysis failed: LLM error: timeout" in md
    data = json.loads(to_json(review))
    assert data["verdict"] == "REQUEST_CHANGES"
    assert data["findings"][0]["severity"] == "critical"
    assert data["severity_counts"] == {"critical": 1, "high": 0, "medium": 0, "low": 1}
    assert data["files_reviewed"] == 2


# ── CLI ───────────────────────────────────
@pytest.fixture
def fake_review(monkeypatch):
    calls = {}

    def fake_run_review(pr_url, **kwargs):
        calls["run"] = (pr_url, kwargs)
        kwargs["progress"]("app/db.py", 1, 1)
        return calls.get("review") or sample_review()

    def fake_post(review, **kwargs):
        calls["post"] = kwargs
        return PostResult(posted=True, event="REQUEST_CHANGES", inline_comments=1, url="https://x/r/1")

    monkeypatch.setattr(cli, "run_review", fake_run_review)
    monkeypatch.setattr(cli, "post_review", fake_post)
    return calls


def test_cli_markdown_to_stdout(fake_review, capsys):
    code = cli.main(["review", "https://github.com/octo/demo/pull/7", "--max-files", "3"])
    out, err = capsys.readouterr()
    assert code == 0
    assert out.startswith("# AutoReview: Add user lookup")
    assert "[1/1] analyzed app/db.py" in err
    assert "Verdict: REQUEST_CHANGES" in err
    assert fake_review["run"][1]["max_files"] == 3
    assert "post" not in fake_review


def test_cli_json_to_file(fake_review, tmp_path, capsys):
    target = tmp_path / "review.json"
    code = cli.main(["review", "octo/demo#7", "--format", "json", "-o", str(target)])
    assert code == 0
    assert json.loads(target.read_text())["pr_number"] == 7
    assert capsys.readouterr().out == ""


def test_cli_fail_on(fake_review):
    assert cli.main(["review", "octo/demo#7", "--fail-on", "high"]) == cli.EXIT_FAIL_ON
    assert cli.main(["review", "octo/demo#7", "--fail-on", "none"]) == cli.EXIT_OK


def test_cli_post_requires_token(fake_review, capsys):
    assert cli.main(["review", "octo/demo#7", "--post"]) == cli.EXIT_USAGE
    assert "GITHUB_TOKEN" in capsys.readouterr().err
    assert "run" not in fake_review


def test_cli_post(fake_review, monkeypatch, capsys):
    monkeypatch.setenv("GITHUB_TOKEN", "tok")
    assert cli.main(["review", "octo/demo#7", "--post", "--max-comments", "5"]) == 0
    assert fake_review["post"] == {"max_comments": 5, "github_token": "tok"}
    assert "Posted a REQUEST_CHANGES review with 1 inline comment(s)." in capsys.readouterr().err


def test_cli_post_failure_returns_error_code_but_prints_review(fake_review, monkeypatch, capsys):
    monkeypatch.setenv("GITHUB_TOKEN", "tok")

    def boom(review, **kwargs):
        raise RuntimeError("403 Resource not accessible by integration")

    monkeypatch.setattr(cli, "post_review", boom)
    assert cli.main(["review", "octo/demo#7", "--post"]) == cli.EXIT_ERROR
    out, err = capsys.readouterr()
    assert out.startswith("# AutoReview") and "Posting the review failed" in err


def test_cli_does_not_post_when_nothing_reviewed(fake_review, monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "tok")
    fake_review["review"] = Review(pr_url="u", owner="o", repo="r", pr_number=1, verdict="APPROVE")
    assert cli.main(["review", "octo/demo#7", "--post"]) == 0
    assert "post" not in fake_review


def test_cli_bad_url_and_missing_url(fake_review, capsys):
    assert cli.main(["review", "https://gitlab.com/o/r/pull/1"]) == cli.EXIT_USAGE
    assert cli.main(["review"]) == cli.EXIT_USAGE
    assert "no PR URL given" in capsys.readouterr().err


def test_cli_missing_groq_key_and_fetch_error(monkeypatch, capsys):
    from autoreview.llm import MissingAPIKeyError
    from autoreview.review import ReviewError

    def no_key(*a, **k):
        raise MissingAPIKeyError("GROQ_API_KEY is not set.")

    monkeypatch.setattr(cli, "run_review", no_key)
    assert cli.main(["review", "octo/demo#7"]) == cli.EXIT_USAGE

    def not_found(*a, **k):
        raise ReviewError("Error fetching PR: 404")

    monkeypatch.setattr(cli, "run_review", not_found)
    assert cli.main(["review", "octo/demo#7"]) == cli.EXIT_ERROR
    assert "404" in capsys.readouterr().err


def test_cli_in_github_actions_reads_event_and_writes_summary(fake_review, monkeypatch, tmp_path):
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"pull_request": {"number": 7, "html_url": "https://github.com/octo/demo/pull/7"}}))
    summary, output = tmp_path / "summary.md", tmp_path / "out.txt"
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("GITHUB_TOKEN", "tok")

    code = cli.main(["review", "--post", "--fail-on", "critical"])

    assert code == cli.EXIT_FAIL_ON
    assert fake_review["run"][0] == "https://github.com/octo/demo/pull/7"
    md = summary.read_text()
    assert "## AutoReview AI: Request changes" in md and "Posted a REQUEST_CHANGES review" in md
    out = output.read_text()
    assert "verdict=REQUEST_CHANGES" in out and "critical=1" in out and "review_url=https://x/r/1" in out


def test_cli_end_to_end_with_mocked_github_and_llm(monkeypatch, tmp_path, capsys):
    """Real fetch -> analyze -> post path; only PyGithub and the LLM are faked."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from autoreview import github_client, review
    from tests.conftest import SAMPLE_PATCH, RoutingLLM, findings_json

    f = SimpleNamespace(filename="app/db.py", patch=SAMPLE_PATCH, status="modified", additions=5, deletions=2)
    pr = MagicMock()
    pr.title, pr.body, pr.changed_files, pr.additions, pr.deletions = "Add lookup", "", 1, 5, 2
    pr.base.ref, pr.head.ref, pr.head.sha = "main", "feat", "abc1234def"
    pr.get_files.return_value = [f]
    pr.get_reviews.return_value = []
    pr.create_review.return_value = SimpleNamespace(html_url="https://github.com/octo/demo/pull/7#pullrequestreview-1")
    repo = MagicMock()
    repo.get_pull.return_value = pr
    client = MagicMock()
    client.get_repo.return_value = repo
    monkeypatch.setattr(github_client, "Github", lambda **kw: client)

    llm = RoutingLLM(findings_json(
        {"line": 5, "severity": "critical", "category": "security", "message": "SQL injection"},
        {"line": 30, "severity": "low", "category": "style", "message": "Outside the diff"},
    ), summary="Parameterize the query.")
    monkeypatch.setattr(review, "get_llm", lambda model=None: llm)
    monkeypatch.setenv("GITHUB_TOKEN", "tok")

    code = cli.main(["review", "https://github.com/octo/demo/pull/7", "--post", "--format", "json"])

    assert code == 0
    data = json.loads(capsys.readouterr().out)
    assert data["verdict"] == "REQUEST_CHANGES" and data["summary"] == "Parameterize the query."
    kwargs = pr.create_review.call_args.kwargs
    assert kwargs["event"] == "REQUEST_CHANGES"
    assert [(c["path"], c["line"]) for c in kwargs["comments"]] == [("app/db.py", 5)]
    assert "Outside the diff" in kwargs["body"]
