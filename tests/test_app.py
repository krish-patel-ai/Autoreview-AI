"""Streamlit UI smoke tests with Streamlit's AppTest. Skipped when Streamlit is not installed
(CI installs requirements-dev.txt, which leaves the UI stack out)."""

from unittest.mock import patch

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from autoreview.llm import MissingAPIKeyError  # noqa: E402
from autoreview.models import FileReview, Finding, Review  # noqa: E402
from autoreview.review import ReviewError  # noqa: E402

PR = "https://github.com/octo/demo/pull/7"


def fake_review(pr_url, **kwargs):
    kwargs["progress"]("app/db.py", 1, 1)
    return Review(
        pr_url=pr_url, owner="octo", repo="demo", pr_number=7, pr_title="Add <b>lookup</b>",
        head_branch="feat", base_branch="main", additions=6, deletions=2, total_files=2, model="m",
        verdict="REQUEST_CHANGES", summary="Fix the SQL injection.",
        files=[FileReview(file="app/db.py", verdict="REQUEST_CHANGES", findings=[
            Finding(file="app/db.py", line=5, severity="critical", category="security",
                    message="SQL <script> injection", suggestion="Use parameters")])],
        skipped_files=["logo.png (no textual diff)"],
    )


def run_app(reviewer, url=PR):
    with patch("autoreview.review.run_review", reviewer):
        at = AppTest.from_file("app.py", default_timeout=30)
        at.run()
        at.text_input(key="pr_url").set_value(url)
        at.button[0].click()
        at.run()
    return at


def test_successful_review_renders():
    at = run_app(fake_review)
    assert not at.exception
    assert [(m.label, m.value) for m in at.metric][:2] == [("Critical", "1"), ("High", "0")]
    assert any("&lt;script&gt;" in m.value for m in at.markdown)  # model text is HTML-escaped
    assert at.expander[0].label.startswith("`app/db.py`")


def test_missing_key_and_fetch_errors():
    def no_key(*a, **k):
        raise MissingAPIKeyError("x")

    def not_found(*a, **k):
        raise ReviewError("Error fetching PR: 404 Not Found")

    assert "GROQ_API_KEY" in run_app(no_key).error[0].value
    assert "private" in run_app(not_found).error[0].value


def test_invalid_url_warns_without_calling_review():
    at = run_app(lambda *a, **k: pytest.fail("should not run"), url="not a url")
    assert "doesn't look like a GitHub PR URL" in at.warning[0].value
