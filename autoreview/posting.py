"""Posting a review to GitHub as ONE review with batched inline comments."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from github import GithubException

from .diff_utils import commentable_lines, map_line
from .github_client import get_github_client
from .models import Finding, Review, sort_findings
from .report import VERDICT_LABEL, findings_table

MARKER = "<!-- autoreview-ai -->"
DEFAULT_MAX_COMMENTS = 20


@dataclass
class ReviewPayload:
    body: str
    event: str
    comments: list[dict] = field(default_factory=list)
    inline: list[Finding] = field(default_factory=list)     # findings placed as inline comments
    outside: list[Finding] = field(default_factory=list)    # findings on lines GitHub would reject
    overflow: list[Finding] = field(default_factory=list)   # valid lines beyond the comment cap


@dataclass
class PostResult:
    posted: bool
    event: str = ""
    inline_comments: int = 0
    url: str = ""
    note: str = ""


def _norm(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def dedupe_findings(findings: list[Finding]) -> list[Finding]:
    """Drop repeats of the same message on the same file and line (keeps the most severe)."""
    seen: set[tuple] = set()
    out = []
    for f in sort_findings(findings):
        key = (f.file, f.line, _norm(f.message))
        if key in seen:
            continue
        seen.add(key)
        out.append(f)
    return out


def comment_body(findings: list[Finding]) -> str:
    parts = []
    for f in findings:
        text = f"**{f.severity}** · {f.category}: {f.message}"
        if f.suggestion:
            text += f"\n\n**Suggestion:** {f.suggestion}"
        parts.append(text)
    return "\n\n---\n\n".join(parts)


def review_body(review: Review, inline_count: int, outside: list[Finding], overflow: list[Finding]) -> str:
    counts = review.severity_counts
    out = [
        f"### AutoReview AI: {VERDICT_LABEL[review.verdict]}",
        "",
        review.summary or "",
        "",
        "| Critical | High | Medium | Low |",
        "|---|---|---|---|",
        f"| {counts['critical']} | {counts['high']} | {counts['medium']} | {counts['low']} |",
        "",
    ]
    if inline_count:
        out.append(f"{inline_count} inline comment(s) on the diff.")
    if outside:
        out += ["", f"**Findings not on a changed line ({len(outside)})** "
                    "(GitHub only accepts inline comments on lines in the diff):", "",
                findings_table(outside, with_suggestion=True)]
    if overflow:
        out += ["", f"**More findings ({len(overflow)})**:", "",
                findings_table(overflow, with_suggestion=True)]
    failed = [fr.file for fr in review.files if fr.parse_mode == "error"]
    if failed:
        out += ["", "Analysis failed for: " + ", ".join(f"`{f}`" for f in failed)]
    if review.skipped_files:
        out += ["", f"<details><summary>Not reviewed ({len(review.skipped_files)})</summary>", ""]
        out += [f"- {s}" for s in review.skipped_files] + ["", "</details>"]
    footer = "AutoReview AI"
    if review.model:
        footer += f" · `{review.model}`"
    if review.head_sha:
        footer += f" · commit {review.head_sha[:7]}"
    out += ["", "---", f"<sub>{footer}</sub>", MARKER]
    return "\n".join(out).strip() + "\n"


def build_review_payload(review: Review, max_comments: int = DEFAULT_MAX_COMMENTS,
                         allow_approve: bool = False, snap: int = 0) -> ReviewPayload:
    """Turn a Review into one GitHub review: body, event and batched inline comments.

    Findings on lines that are not in the diff go into the body. Several findings on the
    same line become one comment. At most `max_comments` inline comments are made (most
    severe first); the rest go into the body. APPROVE is downgraded to COMMENT unless
    allow_approve is set, so automation never approves a PR on its own.
    """
    valid = {fr.file: commentable_lines(fr.patch) for fr in review.files}
    groups: dict[tuple[str, int], list[Finding]] = {}
    outside: list[Finding] = []
    for f in dedupe_findings(review.findings):
        line = map_line(f.line, valid.get(f.file, set()), snap=snap)
        if line is None:
            outside.append(f)
        else:
            groups.setdefault((f.file, line), []).append(f)

    keys = list(groups)  # insertion order = severity order
    inline_keys, extra_keys = keys[:max(0, max_comments)], keys[max(0, max_comments):]
    comments = [
        {"path": path, "line": line, "side": "RIGHT", "body": comment_body(groups[(path, line)])}
        for path, line in inline_keys
    ]
    inline = [f for k in inline_keys for f in groups[k]]
    overflow = [f for k in extra_keys for f in groups[k]]

    event = review.verdict
    if event == "APPROVE" and not allow_approve:
        event = "COMMENT"
    return ReviewPayload(
        body=review_body(review, len(comments), outside, overflow),
        event=event,
        comments=comments,
        inline=inline,
        outside=outside,
        overflow=overflow,
    )


def already_reviewed(pr, head_sha: str) -> bool:
    """True if an AutoReview review for this exact commit already exists (re-run of the same job)."""
    if not head_sha:
        return False
    try:
        for r in pr.get_reviews():
            if MARKER in (r.body or "") and getattr(r, "commit_id", None) == head_sha:
                return True
    except GithubException:
        return False
    return False


def submit_review(pr, body: str, event: str, comments: list[dict], folded_body: str | None = None,
                  commit=None):
    """Create one review, retrying on 422.

    GitHub answers 422 when an inline comment is on a line it cannot resolve, or when a
    user requests changes on their own PR. The retries switch to event COMMENT and/or drop
    the inline comments (using `folded_body`, which should already list them), so a review
    is still posted. Returns (created_review, event_used, comments_used).
    """
    folded_body = folded_body or body
    attempts = [(event, body, comments)]
    if event == "REQUEST_CHANGES":
        attempts.append(("COMMENT", body, comments))
    if comments:
        attempts.append((event, folded_body, []))
        if event == "REQUEST_CHANGES":
            attempts.append(("COMMENT", folded_body, []))

    last_error: GithubException | None = None
    for ev, text, cmts in attempts:
        kwargs = {"body": text, "event": ev, "comments": cmts}
        if commit is not None:
            kwargs["commit"] = commit
        try:
            return pr.create_review(**kwargs), ev, cmts
        except GithubException as e:
            if e.status != 422:
                raise
            last_error = e
    assert last_error is not None
    raise last_error


def post_review(review: Review, max_comments: int = DEFAULT_MAX_COMMENTS, github_token: str | None = None,
                client=None, allow_approve: bool = False, skip_if_reviewed: bool = True) -> PostResult:
    """Post the review as one GitHub review with batched inline comments."""
    payload = build_review_payload(review, max_comments=max_comments, allow_approve=allow_approve)
    g = client or get_github_client(github_token)
    repo = g.get_repo(f"{review.owner}/{review.repo}")
    pr = repo.get_pull(review.pr_number)
    if skip_if_reviewed and already_reviewed(pr, review.head_sha):
        return PostResult(posted=False, event=payload.event,
                          note=f"Already reviewed commit {review.head_sha[:7]}; not posting again.")

    commit = repo.get_commit(review.head_sha) if review.head_sha else None
    folded = build_review_payload(review, max_comments=0, allow_approve=allow_approve)
    created, event, comments = submit_review(pr, payload.body, payload.event, payload.comments,
                                             folded_body=folded.body, commit=commit)
    notes = []
    if event != payload.event:
        notes.append(f"posted as {event} (GitHub refused {payload.event})")
    if payload.comments and not comments:
        notes.append("inline comments moved into the review body (GitHub refused them)")
    url = getattr(created, "html_url", "")
    return PostResult(posted=True, event=event, inline_comments=len(comments),
                      url=url if isinstance(url, str) else "", note="; ".join(notes))
