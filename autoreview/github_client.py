"""GitHub access: PR URL parsing, token resolution and fetching PR data with PyGithub."""

from __future__ import annotations

import fnmatch
import os
import re
from contextvars import ContextVar
from typing import NamedTuple

from github import Auth, Github

from .diff_utils import truncate_patch

MAX_PATCH_CHARS = 3000

# Files that are generated or not worth an LLM call.
DEFAULT_IGNORE = (
    "*.lock", "package-lock.json", "pnpm-lock.yaml", "yarn.lock", "poetry.lock", "Pipfile.lock",
    "Cargo.lock", "go.sum", "*.min.js", "*.min.css", "*.map",
)

# ── GITHUB TOKEN ──────────────────────────
# The token is held in a context variable for the current review, never
# placed in a prompt or a tool argument, so it is not sent to the LLM.
_github_token: ContextVar[str | None] = ContextVar("github_token", default=None)


def set_request_token(token: str | None):
    """Set the GitHub token for the current review. Returns a reset handle."""
    return _github_token.set(token or None)


def reset_request_token(handle) -> None:
    _github_token.reset(handle)


def resolve_token(explicit: str | None = None) -> str | None:
    """Explicit argument first, then the per-review token, then GITHUB_TOKEN, then GH_TOKEN."""
    return (
        explicit
        or _github_token.get()
        or os.environ.get("GITHUB_TOKEN")
        or os.environ.get("GH_TOKEN")
        or None
    )


def get_github_client(github_token: str | None = None) -> Github:
    """Authenticated client when a token is available, anonymous otherwise.

    GITHUB_API_URL (set by GitHub Actions) is honoured so the action also works on
    GitHub Enterprise Server.
    """
    token = resolve_token(github_token)
    kwargs: dict = {}
    api_url = os.environ.get("GITHUB_API_URL", "").rstrip("/")
    if api_url and api_url != "https://api.github.com":
        kwargs["base_url"] = api_url
    if token:
        kwargs["auth"] = Auth.Token(token)
    return Github(**kwargs)


# ── PR URL ────────────────────────────────
def server_url() -> str:
    return (os.environ.get("GITHUB_SERVER_URL") or "https://github.com").rstrip("/")


class PRRef(NamedTuple):
    owner: str
    repo: str
    number: int

    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.repo}"


_NAME = r"[A-Za-z0-9_.-]+"
_SHORT_RE = re.compile(rf"^({_NAME})/({_NAME})#(\d+)$")


def _url_re() -> re.Pattern:
    hosts = [r"(?:www\.)?github\.com"]
    server = os.environ.get("GITHUB_SERVER_URL", "")
    host = re.sub(r"^https?://", "", server).strip("/")
    if host and host not in ("github.com", "www.github.com"):
        hosts.append(re.escape(host))  # GitHub Enterprise Server, as set by GitHub Actions
    return re.compile(
        rf"^(?:https?://)?(?:{'|'.join(hosts)})/({_NAME})/({_NAME})/pull/(\d+)(?:[/?#].*)?$"
    )


def parse_pr_url(pr_url: str) -> PRRef | None:
    """Parse https://github.com/owner/repo/pull/123 (also /files, query strings, owner/repo#123)."""
    text = (pr_url or "").strip()
    match = _url_re().match(text) or _SHORT_RE.match(text)
    if not match:
        return None
    owner, repo, number = match.groups()
    if repo.endswith(".git"):
        repo = repo[:-4]
    if int(number) <= 0:
        return None
    return PRRef(owner, repo, int(number))


def is_ignored(filename: str, patterns=DEFAULT_IGNORE) -> bool:
    base = filename.rsplit("/", 1)[-1]
    return any(fnmatch.fnmatch(base, p) or fnmatch.fnmatch(filename, p) for p in patterns)


# ─────────────────────────────────────────
# CORE FETCH LOGIC
# ─────────────────────────────────────────
def fetch_pr_data(pr_url: str, github_token: str | None = None) -> dict:
    """
    Fetches PR metadata + per-file diffs as structured data.
    Returns a dict (not a string) so callers can loop over files
    individually instead of working with one giant truncated blob.
    Never raises: failures come back as {"success": False, "error": ...}.
    """
    ref = parse_pr_url(pr_url)
    if not ref:
        return {"success": False, "error": "Invalid GitHub PR URL. Format: https://github.com/owner/repo/pull/123"}

    try:
        g = get_github_client(github_token)
        repo_obj = g.get_repo(ref.full_name)
        pr = repo_obj.get_pull(ref.number)

        file_diffs = []
        skipped = []
        for f in pr.get_files():
            if not f.patch:  # binary, too large for the API, or a pure rename
                skipped.append(f"{f.filename} (no textual diff)")
                continue
            if is_ignored(f.filename):
                skipped.append(f"{f.filename} (generated/lock file)")
                continue
            patch, truncated = truncate_patch(f.patch, MAX_PATCH_CHARS)
            file_diffs.append({
                "filename":   f.filename,
                "status":     f.status,      # added/modified/removed/renamed
                "additions":  f.additions,
                "deletions":  f.deletions,
                "patch":      patch,          # size-limited, sent to the LLM
                "full_patch": f.patch,        # used to check which lines can take comments
                "truncated":  truncated,
            })

        return {
            "success":        True,
            "pr_url":         f"{server_url()}/{ref.owner}/{ref.repo}/pull/{ref.number}",
            "pr_title":       pr.title,
            "pr_description": pr.body or "No description",
            "pr_number":      ref.number,
            "owner":          ref.owner,
            "repo":           ref.repo,
            "base_branch":    pr.base.ref,
            "head_branch":    pr.head.ref,
            "head_sha":       pr.head.sha,
            "total_files":    pr.changed_files,
            "additions":      pr.additions,
            "deletions":      pr.deletions,
            "files":          file_diffs,
            "skipped_files":  skipped,
        }

    except Exception as e:
        return {"success": False, "error": f"Error fetching PR: {e}"}


def format_pr_data(data: dict) -> str:
    """Turns structured PR data into the readable text block the agent reads."""
    output = f"""
PR TITLE: {data['pr_title']}
PR NUMBER: #{data['pr_number']}
REPO: {data.get('owner', '')}/{data.get('repo', '')}
DESCRIPTION: {data['pr_description'][:500]}
BRANCH: {data['head_branch']} → {data['base_branch']}
COMMIT_SHA: {data['head_sha']}
STATS: +{data['additions']} additions, -{data['deletions']} deletions, {data['total_files']} files changed

FILES CHANGED:
"""
    for f in data["files"][:10]:  # max 10 files
        output += f"""
--- {f['filename']} ({f['status']}) +{f['additions']}/-{f['deletions']} ---
{f['patch'][:2000]}
"""
    return output.strip()
