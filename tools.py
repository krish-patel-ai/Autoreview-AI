# tools.py — LangChain tools for AutoReview AI (agent mode)
#
# The tools are thin wrappers around the `autoreview` package. Nothing here builds an
# LLM or a GitHub client at import time, so the module imports without any keys.
#
# Inline comments are not posted one by one: post_inline_comment queues them for the
# current review, and post_overall_review submits everything as ONE GitHub review.
# Comments on lines outside the diff (which GitHub rejects) go into the review body.

from __future__ import annotations

import json
from contextvars import ContextVar
from dataclasses import dataclass, field

from dotenv import load_dotenv
from langchain.tools import tool

from autoreview.analyzer import analyze_file
from autoreview.diff_utils import annotate_patch, commentable_lines
from autoreview.github_client import (  # noqa: F401  (re-exported for backwards compatibility)
    fetch_pr_data,
    format_pr_data,
    get_github_client,
    parse_pr_url,
    reset_request_token,
    resolve_token,
    set_request_token,
)
from autoreview.llm import get_llm
from autoreview.posting import DEFAULT_MAX_COMMENTS, MARKER, submit_review

load_dotenv()

VALID_EVENTS = ("APPROVE", "REQUEST_CHANGES", "COMMENT")


# ── PER-REVIEW STATE ──────────────────────
@dataclass
class AgentSession:
    """State shared by the tools during one agent review."""

    patches: dict[tuple, dict[str, str]] = field(default_factory=dict)   # (owner, repo, n) -> {file: patch}
    head_sha: dict[tuple, str] = field(default_factory=dict)
    pending: dict[tuple, list[dict]] = field(default_factory=dict)       # queued inline comments
    outside: dict[tuple, list[str]] = field(default_factory=dict)        # comments GitHub would reject


_session: ContextVar[AgentSession | None] = ContextVar("agent_session", default=None)


def start_session():
    """Start a review session. Returns a handle for end_session()."""
    return _session.set(AgentSession())


def end_session(handle) -> None:
    _session.reset(handle)


def current_session() -> AgentSession | None:
    return _session.get()


# ── INPUT PARSING ─────────────────────────
def parse_inline_comment_input(comment_data: str) -> dict:
    """Parse 'owner|repo|pr_number|commit_sha|filename|line_number|comment_body'.

    The body may itself contain '|'. Raises ValueError with a readable message.
    """
    parts = (comment_data or "").split("|")
    if len(parts) < 7:
        raise ValueError("Need format: owner|repo|pr_number|commit_sha|filename|line_number|comment")
    try:
        pr_number = int(parts[2].strip().lstrip("#"))
        line = int(parts[5].strip().lstrip("Ll"))
    except ValueError:
        raise ValueError("pr_number and line_number must be integers") from None
    body = "|".join(parts[6:]).strip()
    if not body:
        raise ValueError("comment body is empty")
    return {
        "owner": parts[0].strip(),
        "repo": parts[1].strip(),
        "pr_number": pr_number,
        "commit_sha": parts[3].strip(),
        "filename": parts[4].strip(),
        "line": line,
        "body": body,
    }


def parse_overall_review_input(review_data: str) -> dict:
    """Parse 'owner|repo|pr_number|EVENT|summary_body'. Unknown events fall back to COMMENT."""
    parts = (review_data or "").split("|")
    if len(parts) < 5:
        raise ValueError("Need format: owner|repo|pr_number|APPROVE or REQUEST_CHANGES or COMMENT|summary")
    try:
        pr_number = int(parts[2].strip().lstrip("#"))
    except ValueError:
        raise ValueError("pr_number must be an integer") from None
    event = parts[3].strip().upper().replace(" ", "_")
    if event not in VALID_EVENTS:
        event = "COMMENT"
    return {
        "owner": parts[0].strip(),
        "repo": parts[1].strip(),
        "pr_number": pr_number,
        "event": event,
        "body": "|".join(parts[4:]).strip(),
    }


# ─────────────────────────────────────────
# TOOL 1 — FETCH PR DIFF
# ─────────────────────────────────────────
@tool
def fetch_pr_diff(pr_url: str) -> str:
    """
    Fetches the diff and metadata from a GitHub Pull Request URL.
    Returns structured info: PR title, description, commit SHA, changed files and their diffs.
    Diff lines are prefixed with their new-file line number; use those numbers for inline comments.
    Input: GitHub PR URL like https://github.com/owner/repo/pull/123
    """
    data = fetch_pr_data(pr_url)
    if not data["success"]:
        return f"ERROR: {data['error']}"
    session = current_session()
    if session is not None:
        key = (data["owner"], data["repo"], data["pr_number"])
        session.patches[key] = {f["filename"]: f.get("full_patch") or f["patch"] for f in data["files"]}
        session.head_sha[key] = data["head_sha"]
    shown = dict(data, files=[dict(f, patch=annotate_patch(f["patch"]) or f["patch"]) for f in data["files"]])
    return format_pr_data(shown)


# ─────────────────────────────────────────
# TOOL 2 — ANALYZE DIFF
# ─────────────────────────────────────────
def _guess_filename(file_info: str) -> str:
    first = (file_info or "").strip().splitlines()[0] if (file_info or "").strip() else ""
    for prefix in ("---", "File:", "+++ b/", "FILE:"):
        if first.startswith(prefix):
            name = first[len(prefix):].strip().split(" ")[0]
            if name:
                return name
    return "unknown"


@tool
def analyze_diff(file_info: str) -> str:
    """
    Analyzes a code diff and returns review findings as JSON.
    Input: string containing filename and its diff/patch
    Returns: {"file", "verdict", "summary",
              "findings": [{"line", "severity", "category", "message", "suggestion"}]}
    """
    try:
        llm = get_llm()
    except Exception as e:
        return f"ERROR analyzing diff: {e}"
    name = _guess_filename(file_info)
    review = analyze_file({"filename": name, "patch": "", "block": file_info}, llm)
    if review.parse_mode == "error":
        return f"ERROR analyzing diff: {review.error}"
    return json.dumps({
        "file": review.file,
        "verdict": review.verdict,
        "summary": review.summary,
        "findings": [f.model_dump(exclude={"file"}) for f in review.findings],
    }, indent=2)


# ─────────────────────────────────────────
# TOOL 3 — INLINE COMMENTS (queued, posted with the overall review)
# ─────────────────────────────────────────
@tool
def post_inline_comment(comment_data: str) -> str:
    """
    Adds an inline review comment on a GitHub PR line. Comments are collected and posted
    together with the overall review (post_overall_review), as one GitHub review.
    Input format: 'owner|repo|pr_number|commit_sha|filename|line_number|comment_body'
    Returns: what happened to the comment, or an error message
    """
    try:
        c = parse_inline_comment_input(comment_data)
    except ValueError as e:
        return f"ERROR: {e}"
    if not resolve_token():
        return "ERROR: GitHub token required to post comments"

    session = current_session()
    if session is None:
        # Used outside review_pr(): post right away as a single-comment review.
        try:
            g = get_github_client()
            repo_obj = g.get_repo(f"{c['owner']}/{c['repo']}")
            pr = repo_obj.get_pull(c["pr_number"])
            pr.create_review_comment(body=f"**AutoReview AI:** {c['body']}",
                                     commit=repo_obj.get_commit(c["commit_sha"]),
                                     path=c["filename"], line=c["line"])
            return f"Comment posted on {c['filename']} line {c['line']}"
        except Exception as e:
            return f"ERROR posting comment: {e}"

    key = (c["owner"], c["repo"], c["pr_number"])
    patch = session.patches.get(key, {}).get(c["filename"])
    if patch is not None and c["line"] not in commentable_lines(patch):
        session.outside.setdefault(key, []).append(f"`{c['filename']}` line {c['line']}: {c['body']}")
        return (f"Line {c['line']} of {c['filename']} is not part of the diff, so GitHub would reject an "
                "inline comment there; it will be included in the overall review body instead.")
    queue = session.pending.setdefault(key, [])
    if any(q["path"] == c["filename"] and q["line"] == c["line"] and q["body"] == c["body"] for q in queue):
        return f"Duplicate comment on {c['filename']} line {c['line']} ignored."
    queue.append({"path": c["filename"], "line": c["line"], "side": "RIGHT", "body": c["body"]})
    if c["commit_sha"]:
        session.head_sha.setdefault(key, c["commit_sha"])
    return f"Queued comment on {c['filename']} line {c['line']}; it will be posted with the overall review."


# ─────────────────────────────────────────
# TOOL 4 — POST OVERALL REVIEW
# ─────────────────────────────────────────
@tool
def post_overall_review(review_data: str) -> str:
    """
    Posts the overall PR review (APPROVE, REQUEST_CHANGES or COMMENT) on GitHub, together
    with all queued inline comments, as one review.
    Input format: 'owner|repo|pr_number|APPROVE or REQUEST_CHANGES or COMMENT|summary_body'
    Returns: success or error message
    """
    try:
        r = parse_overall_review_input(review_data)
    except ValueError as e:
        return f"ERROR: {e}"
    if not resolve_token():
        return "Review NOT posted (GitHub token missing)"

    key = (r["owner"], r["repo"], r["pr_number"])
    session = current_session()
    comments = session.pending.get(key, []) if session else []
    outside = session.outside.get(key, []) if session else []
    overflow = comments[DEFAULT_MAX_COMMENTS:]
    comments = comments[:DEFAULT_MAX_COMMENTS]

    def body_with(extra: list[str]) -> str:
        text = f"### AutoReview AI\n\n{r['body']}\n"
        if extra:
            text += "\n**Comments not placed inline:**\n\n" + "\n".join(f"- {x}" for x in extra) + "\n"
        return text + f"\n---\n<sub>AutoReview AI</sub>\n{MARKER}\n"

    def describe(c: dict) -> str:
        return f"`{c['path']}` line {c['line']}: {c['body']}"

    try:
        g = get_github_client()
        repo_obj = g.get_repo(f"{r['owner']}/{r['repo']}")
        pr = repo_obj.get_pull(r["pr_number"])
        sha = session.head_sha.get(key) if session else None
        commit = repo_obj.get_commit(sha) if sha else None
        _, event, used = submit_review(
            pr,
            body_with(outside + [describe(c) for c in overflow]),
            r["event"],
            comments,
            folded_body=body_with(outside + [describe(c) for c in comments + overflow]),
            commit=commit,
        )
    except Exception as e:
        return f"ERROR posting review: {e}"
    if session:
        session.pending.pop(key, None)
        session.outside.pop(key, None)
    return f"Overall review posted: {event} with {len(used)} inline comment(s)"


AGENT_TOOLS = [fetch_pr_diff, analyze_diff, post_inline_comment, post_overall_review]
