from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from autoreview import github_client as gc
from autoreview.github_client import (
    PRRef,
    fetch_pr_data,
    format_pr_data,
    parse_pr_url,
    reset_request_token,
    resolve_token,
    set_request_token,
)


@pytest.mark.parametrize("url,expected", [
    ("https://github.com/octo/demo/pull/7", PRRef("octo", "demo", 7)),
    ("http://github.com/octo/demo/pull/7", PRRef("octo", "demo", 7)),
    ("github.com/octo/demo/pull/7", PRRef("octo", "demo", 7)),
    ("https://www.github.com/octo/demo/pull/7/files", PRRef("octo", "demo", 7)),
    ("https://github.com/octo/demo/pull/7/", PRRef("octo", "demo", 7)),
    ("https://github.com/octo/demo/pull/7?w=1#discussion_r1", PRRef("octo", "demo", 7)),
    ("  https://github.com/my-org/my.repo_name/pull/123  ", PRRef("my-org", "my.repo_name", 123)),
    ("octo/demo#42", PRRef("octo", "demo", 42)),
])
def test_parse_pr_url_valid(url, expected):
    assert parse_pr_url(url) == expected


@pytest.mark.parametrize("url", [
    "",
    None,
    "https://github.com/octo/demo",
    "https://github.com/octo/demo/issues/7",
    "https://github.com/octo/demo/pull/abc",
    "https://github.com/octo/demo/pull/0",
    "https://notgithub.com/octo/demo/pull/7",
    "https://github.com.evil.io/octo/demo/pull/7",
    "https://gitlab.com/octo/demo/pull/7",
])
def test_parse_pr_url_invalid(url):
    assert parse_pr_url(url) is None


def test_parse_pr_url_enterprise_host(monkeypatch):
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://ghe.example.com")
    assert parse_pr_url("https://ghe.example.com/team/svc/pull/3") == PRRef("team", "svc", 3)
    assert parse_pr_url("https://github.com/octo/demo/pull/7") == PRRef("octo", "demo", 7)


def test_token_resolution_order(monkeypatch):
    assert resolve_token() is None
    monkeypatch.setenv("GH_TOKEN", "gh-env")
    assert resolve_token() == "gh-env"
    monkeypatch.setenv("GITHUB_TOKEN", "github-env")
    assert resolve_token() == "github-env"
    handle = set_request_token("per-review")
    try:
        assert resolve_token() == "per-review"
        assert resolve_token("explicit") == "explicit"
    finally:
        reset_request_token(handle)
    assert resolve_token() == "github-env"


def test_empty_request_token_falls_through(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "env")
    handle = set_request_token("")
    try:
        assert resolve_token() == "env"
    finally:
        reset_request_token(handle)


def test_get_github_client_uses_token_and_enterprise_url(monkeypatch):
    fake = MagicMock()
    monkeypatch.setattr(gc, "Github", fake)
    gc.get_github_client()
    assert fake.call_args.kwargs == {}
    monkeypatch.setenv("GITHUB_API_URL", "https://ghe.example.com/api/v3")
    gc.get_github_client("tok")
    kwargs = fake.call_args.kwargs
    assert kwargs["base_url"] == "https://ghe.example.com/api/v3"
    assert kwargs["auth"].token == "tok"


def _file(name, patch, status="modified", additions=1, deletions=0):
    return SimpleNamespace(filename=name, patch=patch, status=status, additions=additions, deletions=deletions)


def _fake_github(files):
    pr = SimpleNamespace(
        title="Add feature", body=None, changed_files=len(files), additions=10, deletions=2,
        base=SimpleNamespace(ref="main"), head=SimpleNamespace(ref="feat", sha="deadbeef"),
        get_files=lambda: files,
    )
    repo = MagicMock()
    repo.get_pull.return_value = pr
    client = MagicMock()
    client.get_repo.return_value = repo
    return client, repo


def test_fetch_pr_data_with_mocked_pygithub(monkeypatch):
    long_patch = "@@ -1,1 +1,400 @@\n" + "".join(f"+line {i}\n" for i in range(400))
    files = [
        _file("src/app.py", "@@ -1,1 +1,2 @@\n a\n+b"),
        _file("logo.png", None),
        _file("package-lock.json", "@@ -1 +1 @@\n-x\n+y"),
        _file("src/big.py", long_patch, additions=400),
    ]
    client, repo = _fake_github(files)
    calls = {}

    def fake_client(token=None):
        calls["token"] = token
        return client

    monkeypatch.setattr(gc, "get_github_client", fake_client)
    data = fetch_pr_data("https://github.com/octo/demo/pull/7/files", github_token="t0k")

    assert data["success"] is True
    assert calls["token"] == "t0k"
    client.get_repo.assert_called_once_with("octo/demo")
    repo.get_pull.assert_called_once_with(7)
    assert data["pr_url"] == "https://github.com/octo/demo/pull/7"
    assert data["pr_description"] == "No description"
    assert data["head_sha"] == "deadbeef"
    assert [f["filename"] for f in data["files"]] == ["src/app.py", "src/big.py"]
    assert data["skipped_files"] == ["logo.png (no textual diff)", "package-lock.json (generated/lock file)"]
    big = data["files"][1]
    assert big["truncated"] is True
    assert len(big["patch"]) <= gc.MAX_PATCH_CHARS
    assert big["full_patch"] == long_patch
    assert big["patch"].endswith(big["patch"].splitlines()[-1])  # cut at a line boundary


def test_fetch_pr_data_invalid_url_makes_no_api_call(monkeypatch):
    monkeypatch.setattr(gc, "get_github_client", lambda *_: pytest.fail("should not be called"))
    data = fetch_pr_data("https://example.com/not-a-pr")
    assert data["success"] is False
    assert "Invalid GitHub PR URL" in data["error"]


def test_fetch_pr_data_api_error(monkeypatch):
    client = MagicMock()
    client.get_repo.side_effect = RuntimeError("404 Not Found")
    monkeypatch.setattr(gc, "get_github_client", lambda *_: client)
    data = fetch_pr_data("https://github.com/octo/missing/pull/1")
    assert data == {"success": False, "error": "Error fetching PR: 404 Not Found"}


def test_format_pr_data(pr_data):
    text = format_pr_data(pr_data)
    assert text.startswith("PR TITLE: Add user lookup")
    assert "PR NUMBER: #7" in text
    assert "REPO: octo/demo" in text
    assert "BRANCH: feature/users → main" in text
    assert "COMMIT_SHA: abc1234def5678" in text
    assert "STATS: +6 additions, -2 deletions, 2 files changed" in text
    assert "--- app/db.py (modified) +5/-2 ---" in text
    assert "--- README.md (modified) +1/-0 ---" in text


def test_format_pr_data_caps_files_and_patch_size(pr_data):
    pr_data["files"] = [dict(pr_data["files"][0], filename=f"f{i}.py", patch="x" * 5000) for i in range(12)]
    text = format_pr_data(pr_data)
    assert "f9.py" in text and "f10.py" not in text
    assert "x" * 2001 not in text
