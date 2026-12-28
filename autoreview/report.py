"""Rendering a Review as Markdown / JSON (CLI output, downloads, job summary, review body)."""

from __future__ import annotations

import json

from .models import Finding, Review, sort_findings

VERDICT_LABEL = {
    "APPROVE": "Approve",
    "REQUEST_CHANGES": "Request changes",
    "COMMENT": "Comment",
}


def _cell(text: str, limit: int = 300) -> str:
    """Make text safe for one Markdown table cell."""
    text = " ".join(str(text or "").split())
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    return text.replace("|", "\\|")


def counts_line(review: Review) -> str:
    counts = review.severity_counts
    total = sum(counts.values())
    if not total:
        return "no findings"
    return f"{total} finding(s): " + ", ".join(f"{n} {sev}" for sev, n in counts.items() if n)


def findings_table(findings: list[Finding], with_suggestion: bool = False) -> str:
    if not findings:
        return "_No findings._"
    header = "| Severity | Category | File | Line | Finding |"
    sep = "|---|---|---|---|---|"
    if with_suggestion:
        header = header[:-1] + " Suggestion |"
        sep += "---|"
    rows = [header, sep]
    for f in sort_findings(findings):
        row = (f"| {f.severity} | {f.category} | `{_cell(f.file, 120)}` | {f.line or '-'} "
               f"| {_cell(f.message)} |")
        if with_suggestion:
            row += f" {_cell(f.suggestion) or '-'} |"
        rows.append(row)
    return "\n".join(rows)


def to_markdown(review: Review) -> str:
    """Full human-readable report."""
    out = [
        f"# AutoReview: {review.pr_title or review.pr_url}",
        "",
        f"**Verdict:** {VERDICT_LABEL[review.verdict]} (`{review.verdict}`)  ",
        f"**PR:** {review.pr_url}  ",
        f"**Branch:** `{review.head_branch}` → `{review.base_branch}` · "
        f"+{review.additions}/-{review.deletions} · {review.total_files} file(s) changed  ",
        f"**Reviewed:** {review.files_reviewed} file(s), {counts_line(review)}"
        + (f" · model `{review.model}`" if review.model else ""),
        "",
        "## Summary",
        "",
        review.summary or "_No summary._",
        "",
        "## Findings",
        "",
        findings_table(review.findings),
    ]
    for fr in review.files:
        out += ["", f"### `{fr.file}`", "",
                f"Verdict: `{fr.verdict}` · +{fr.additions}/-{fr.deletions}"
                + (" · parsed from text fallback" if fr.parse_mode == "text" else "")]
        if fr.summary:
            out += ["", fr.summary]
        if fr.error:
            out += ["", f"> Analysis failed: {fr.error}"]
        for f in fr.findings:
            loc = f"line {f.line}" if f.line else "no line"
            out += ["", f"- **{f.severity}** · {f.category} · {loc}: {f.message}"]
            if f.suggestion:
                out.append(f"  - Suggestion: {f.suggestion}")
        if fr.parse_mode == "text" and not fr.findings and fr.raw:
            out += ["", "```text", fr.raw.strip(), "```"]
    if review.skipped_files:
        out += ["", "## Not reviewed", ""] + [f"- {s}" for s in review.skipped_files]
    return "\n".join(out).rstrip() + "\n"


def review_to_dict(review: Review) -> dict:
    data = review.model_dump(mode="json")
    data["findings"] = [f.model_dump(mode="json") for f in sort_findings(review.findings)]
    return data


def to_json(review: Review) -> str:
    return json.dumps(review_to_dict(review), indent=2, ensure_ascii=False)


def step_summary_markdown(review: Review, post_note: str | None = None) -> str:
    """Markdown for $GITHUB_STEP_SUMMARY: verdict, counts and the findings table."""
    counts = review.severity_counts
    out = [
        f"## AutoReview AI: {VERDICT_LABEL[review.verdict]}",
        "",
        f"**{_cell(review.pr_title, 200)}** ({review.pr_url})",
        "",
        "| Critical | High | Medium | Low | Files reviewed |",
        "|---|---|---|---|---|",
        f"| {counts['critical']} | {counts['high']} | {counts['medium']} | {counts['low']} "
        f"| {review.files_reviewed} of {review.total_files} |",
        "",
        review.summary or "",
        "",
        "### Findings",
        "",
        findings_table(review.findings, with_suggestion=True),
    ]
    failed = [fr for fr in review.files if fr.parse_mode == "error"]
    if failed:
        out += ["", "### Analysis errors", ""] + [f"- `{fr.file}`: {_cell(fr.error or '')}" for fr in failed]
    if review.skipped_files:
        out += ["", "<details><summary>Not reviewed ({})</summary>".format(len(review.skipped_files)), ""]
        out += [f"- {_cell(s, 200)}" for s in review.skipped_files] + ["", "</details>"]
    if post_note:
        out += ["", f"_{post_note}_"]
    return "\n".join(out).rstrip() + "\n"
