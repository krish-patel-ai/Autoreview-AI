from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from github import GithubException

from autoreview.models import FileReview, Finding, Review
from autoreview.posting import (
    MARKER,
    already_reviewed,
    build_review_payload,
    dedupe_findings,
    post_review,
)
from tests.conftest import SAMPLE_PATCH

# SAMPLE_PATCH commentable new lines: 1-8 and 22-24


def make_review(findings, verdict="REQUEST_CHANGES", head_sha="abc1234def"):
    return Review(
        pr_url="https://github.com/octo/demo/pull/7", owner="octo", repo="demo", pr_number=7,
        pr_title="T", head_sha=head_sha, verdict=verdict, summary="Overall summary.", model="m",
        files=[FileReview(file="app/db.py", patch=SAMPLE_PATCH, findings=findings)],
    )


def F(line, sev="medium", msg=None, cat="bug", file="app/db.py"):
    return Finding(file=file, line=line, severity=sev, category=cat, message=msg or f"issue at {line}",
                   suggestion="fix it")


def test_inline_vs_body_placement():
    review = make_review([F(5, "critical"), F(15, "high", "between hunks"), F(None, "low", "general"),
                          F(23, "low"), F(3, "medium", file="other.py")])
    p = build_review_payload(review)
    assert [(c["path"], c["line"], c["side"]) for c in p.comments] == [("app/db.py", 5, "RIGHT"),
                                                                       ("app/db.py", 23, "RIGHT")]
    assert {f.message for f in p.outside} == {"between hunks", "general", "issue at 3"}
    assert "between hunks" in p.body and "general" in p.body
    assert "Findings not on a changed line (3)" in p.body
    assert "2 inline comment(s)" in p.body
    assert MARKER in p.body
    assert "**critical** · bug: issue at 5" in p.comments[0]["body"]
    assert "**Suggestion:** fix it" in p.comments[0]["body"]


def test_same_line_findings_merge_into_one_comment():
    review = make_review([F(5, "low", "style nit", "style"), F(5, "critical", "sql injection", "security")])
    p = build_review_payload(review)
    assert len(p.comments) == 1
    body = p.comments[0]["body"]
    assert body.index("sql injection") < body.index("style nit")


def test_dedupe():
    findings = [F(5, "low", "Unused import!"), F(5, "high", "unused import"), F(6, "low", "unused import")]
    out = dedupe_findings(findings)
    assert [(f.line, f.severity) for f in out] == [(5, "high"), (6, "low")]


def test_comment_cap_moves_rest_to_body():
    review = make_review([F(n, "low", f"m{n}") for n in (1, 2, 3, 4, 5)] + [F(22, "critical", "worst")])
    p = build_review_payload(review, max_comments=2)
    assert [c["line"] for c in p.comments] == [22, 1]  # most severe first
    assert [f.line for f in p.overflow] == [2, 3, 4, 5]
    assert "More findings (4)" in p.body


def test_max_comments_zero_puts_everything_in_body():
    p = build_review_payload(make_review([F(5, "high")]), max_comments=0)
    assert p.comments == [] and len(p.overflow) == 1


@pytest.mark.parametrize("verdict,allow,expected", [
    ("APPROVE", False, "COMMENT"),
    ("APPROVE", True, "APPROVE"),
    ("REQUEST_CHANGES", False, "REQUEST_CHANGES"),
    ("COMMENT", False, "COMMENT"),
])
def test_never_approves_unless_allowed(verdict, allow, expected):
    assert build_review_payload(make_review([], verdict=verdict), allow_approve=allow).event == expected


def _client(pr):
    repo = MagicMock()
    repo.get_pull.return_value = pr
    repo.get_commit.return_value = SimpleNamespace(sha="abc1234def")
    client = MagicMock()
    client.get_repo.return_value = repo
    return client, repo


def test_post_review_one_call_with_batched_comments():
    pr = MagicMock()
    pr.get_reviews.return_value = []
    pr.create_review.return_value = SimpleNamespace(html_url="https://github.com/octo/demo/pull/7#r1")
    client, repo = _client(pr)
    result = post_review(make_review([F(5, "critical"), F(23, "low"), F(99, "high")]), client=client)

    pr.create_review.assert_called_once()
    kwargs = pr.create_review.call_args.kwargs
    assert kwargs["event"] == "REQUEST_CHANGES"
    assert len(kwargs["comments"]) == 2
    assert kwargs["commit"].sha == "abc1234def"
    assert "issue at 99" in kwargs["body"]
    repo.get_commit.assert_called_once_with("abc1234def")
    pr.create_review_comment.assert_not_called()
    assert result.posted and result.inline_comments == 2 and result.event == "REQUEST_CHANGES"
    assert result.url.endswith("#r1") and result.note == ""


def test_post_review_folds_comments_when_github_rejects_lines():
    pr = MagicMock()
    pr.get_reviews.return_value = []
    calls = []

    def create_review(**kwargs):
        calls.append(kwargs)
        if kwargs["comments"]:
            raise GithubException(422, {"message": "Line could not be resolved"}, None)
        return SimpleNamespace(html_url="u")

    pr.create_review.side_effect = create_review
    client, _ = _client(pr)
    result = post_review(make_review([F(5, "medium")], verdict="COMMENT"), client=client)
    assert len(calls) == 2
    assert calls[1]["comments"] == [] and "issue at 5" in calls[1]["body"]
    assert result.inline_comments == 0
    assert "moved into the review body" in result.note


def test_post_review_own_pr_request_changes_falls_back_to_comment():
    pr = MagicMock()
    pr.get_reviews.return_value = []
    calls = []

    def create_review(**kwargs):
        calls.append(kwargs)
        if kwargs["event"] == "REQUEST_CHANGES":
            raise GithubException(422, {"message": "Can not request changes on your own pull request"}, None)
        return SimpleNamespace(html_url="u")

    pr.create_review.side_effect = create_review
    client, _ = _client(pr)
    result = post_review(make_review([F(5, "critical")]), client=client)
    assert [c["event"] for c in calls] == ["REQUEST_CHANGES", "COMMENT"]
    assert calls[1]["comments"]  # comments kept
    assert result.event == "COMMENT" and "GitHub refused REQUEST_CHANGES" in result.note


def test_post_review_other_errors_propagate():
    pr = MagicMock()
    pr.get_reviews.return_value = []
    pr.create_review.side_effect = GithubException(403, {"message": "Resource not accessible"}, None)
    client, _ = _client(pr)
    with pytest.raises(GithubException):
        post_review(make_review([F(5)]), client=client)
    assert pr.create_review.call_count == 1


def test_post_review_skips_commit_already_reviewed():
    pr = MagicMock()
    pr.get_reviews.return_value = [SimpleNamespace(body=f"old\n{MARKER}", commit_id="abc1234def")]
    client, _ = _client(pr)
    result = post_review(make_review([F(5)]), client=client)
    assert result.posted is False and "Already reviewed" in result.note
    pr.create_review.assert_not_called()


def test_already_reviewed_needs_marker_and_same_commit():
    pr = MagicMock()
    pr.get_reviews.return_value = [SimpleNamespace(body="human review", commit_id="abc"),
                                   SimpleNamespace(body=MARKER, commit_id="old")]
    assert already_reviewed(pr, "abc") is False
    assert already_reviewed(pr, "") is False
