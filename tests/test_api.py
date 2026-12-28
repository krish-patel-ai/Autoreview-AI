import pytest
from fastapi.testclient import TestClient

from autoreview import api
from autoreview.llm import MissingAPIKeyError
from autoreview.models import FileReview, Finding, Review
from autoreview.posting import PostResult
from autoreview.review import ReviewError

PR = "https://github.com/octo/demo/pull/7"


def make_review(**kw):
    findings = [Finding(file="app/db.py", line=5, severity="high", category="security", message="SQL injection"),
                Finding(file="app/db.py", line=9, severity="critical", category="bug", message="Crash")]
    defaults = dict(pr_url=PR, owner="octo", repo="demo", pr_number=7, pr_title="Add lookup",
                    head_branch="feat", base_branch="main", head_sha="abc", additions=3, deletions=1,
                    total_files=1, model="m", verdict="REQUEST_CHANGES", summary="Fix it.",
                    files=[FileReview(file="app/db.py", findings=findings, verdict="REQUEST_CHANGES")])
    defaults.update(kw)
    return Review(**defaults)


@pytest.fixture
def client():
    state = {"settings": api.Settings(github_token=None, api_key=None), "review": make_review(),
             "reviewer_calls": [], "poster_calls": []}

    def reviewer(pr_url, **kwargs):
        state["reviewer_calls"].append((pr_url, kwargs))
        if isinstance(state["review"], Exception):
            raise state["review"]
        return state["review"]

    def poster(review, **kwargs):
        state["poster_calls"].append(kwargs)
        if isinstance(state.get("post"), Exception):
            raise state["post"]
        return state.get("post") or PostResult(posted=True, event="REQUEST_CHANGES", inline_comments=2, url="https://r")

    api.app.dependency_overrides[api.get_settings] = lambda: state["settings"]
    api.app.dependency_overrides[api.get_reviewer] = lambda: reviewer
    api.app.dependency_overrides[api.get_poster] = lambda: poster
    with TestClient(api.app) as c:
        c.state = state
        yield c
    api.app.dependency_overrides.clear()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["llm_configured"] is False and body["github_token_configured"] is False
    assert body["model"] == "openai/gpt-oss-120b"


def test_review_returns_structured_result(client):
    r = client.post("/review", json={"pr_url": PR, "max_files": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["verdict"] == "REQUEST_CHANGES"
    assert body["pr"]["number"] == 7 and body["pr"]["title"] == "Add lookup"
    assert [f["severity"] for f in body["findings"]] == ["critical", "high"]
    assert body["severity_counts"] == {"critical": 1, "high": 1, "medium": 0, "low": 0}
    assert body["files_reviewed"] == 1 and body["files"][0]["findings"] == 2
    assert body["posted"] is False
    url, kwargs = client.state["reviewer_calls"][0]
    assert url == PR and kwargs == {"github_token": None, "max_files": 3, "model": None}
    assert client.state["poster_calls"] == []


@pytest.mark.parametrize("payload", [
    {"pr_url": "https://gitlab.com/o/r/merge_requests/1"},
    {"pr_url": PR, "max_files": 0},
    {"pr_url": PR, "max_files": 500},
    {},
])
def test_review_validation_errors(client, payload):
    assert client.post("/review", json=payload).status_code == 422


def test_request_body_token_is_ignored(client):
    r = client.post("/review", json={"pr_url": PR, "github_token": "ghp_from_client"})
    assert r.status_code == 200
    assert client.state["reviewer_calls"][0][1]["github_token"] is None


def test_post_without_server_token_is_rejected(client):
    r = client.post("/review", json={"pr_url": PR, "post": True})
    assert r.status_code == 400
    assert "GITHUB_TOKEN" in r.json()["detail"]
    assert client.state["reviewer_calls"] == []


def test_post_with_server_token(client):
    client.state["settings"] = api.Settings(github_token="server-token", api_key=None, max_comments=7)
    r = client.post("/review", json={"pr_url": PR, "post": True})
    body = r.json()
    assert r.status_code == 200
    assert body["posted"] is True and body["posted_event"] == "REQUEST_CHANGES"
    assert body["review_url"] == "https://r"
    assert client.state["reviewer_calls"][0][1]["github_token"] == "server-token"
    assert client.state["poster_calls"] == [{"max_comments": 7, "github_token": "server-token"}]


def test_post_failure_still_returns_review(client):
    client.state["settings"] = api.Settings(github_token="t", api_key=None)
    client.state["post"] = RuntimeError("403 Forbidden")
    body = client.post("/review", json={"pr_url": PR, "post": True}).json()
    assert body["posted"] is False and "403 Forbidden" in body["post_note"]
    assert body["verdict"] == "REQUEST_CHANGES"


def test_post_skipped_when_nothing_reviewed(client):
    client.state["settings"] = api.Settings(github_token="t", api_key=None)
    client.state["review"] = make_review(files=[], verdict="APPROVE")
    body = client.post("/review", json={"pr_url": PR, "post": True}).json()
    assert body["posted"] is False and "Nothing to review" in body["post_note"]
    assert client.state["poster_calls"] == []


@pytest.mark.parametrize("error,status", [
    (MissingAPIKeyError("GROQ_API_KEY is not set."), 503),
    (ReviewError("Error fetching PR: 404"), 502),
])
def test_review_errors(client, error, status):
    client.state["review"] = error
    r = client.post("/review", json={"pr_url": PR})
    assert r.status_code == status
    assert str(error) in r.json()["detail"]


def test_api_key_required_when_configured(client):
    client.state["settings"] = api.Settings(github_token=None, api_key="s3cret")
    assert client.post("/review", json={"pr_url": PR}).status_code == 401
    assert client.post("/review", json={"pr_url": PR}, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/review", json={"pr_url": PR}, headers={"X-API-Key": "s3cret"}).status_code == 200
    assert client.get("/health").status_code == 200


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "env-token")
    monkeypatch.setenv("AUTOREVIEW_API_KEY", "k")
    s = api.get_settings()
    assert (s.github_token, s.api_key, s.max_comments) == ("env-token", "k", 20)
