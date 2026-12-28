"""Per-file structured analysis, verdict logic and the overall summary."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from .diff_utils import annotate_patch
from .llm import message_text
from .models import FileReview, Finding, Review, normalize_verdict, sort_findings

JSON_SYSTEM_PROMPT = """You are a senior software engineer reviewing one file of a pull request.
The diff is shown with new-file line numbers in the left column. '+' lines were added,
lines with a blank marker are unchanged context, and '-' lines were removed (they have no new-file number).

Report only real problems in this change: bugs, security issues, performance problems, and
style or maintainability issues that matter. No praise and no formatting nitpicks.

Respond with ONE JSON object and nothing else, in exactly this shape:
{
  "verdict": "APPROVE" | "REQUEST_CHANGES" | "COMMENT",
  "summary": "<one sentence assessment of this file>",
  "findings": [
    {
      "line": <new-file line number from the left column, or null if not tied to one line>,
      "severity": "critical" | "high" | "medium" | "low",
      "category": "bug" | "security" | "performance" | "style",
      "message": "<what is wrong and why it matters>",
      "suggestion": "<a concrete fix>"
    }
  ]
}

Severity guide: critical = exploitable security hole, data loss, or a crash on a common path;
high = a likely bug or security weakness; medium = an edge-case bug or a notable performance issue;
low = style or maintainability. Use an empty findings list when the change looks fine."""

# The original text format. Used as a fallback when the JSON answer cannot be parsed.
LEGACY_SYSTEM_PROMPT = """You are a senior software engineer doing a code review.
Analyze the code diff carefully and provide specific, actionable feedback.

Return your review in EXACTLY this format:
BUGS:
- <line number if known>: <specific bug description> or NONE

SECURITY:
- <line number if known>: <security issue> or NONE

STYLE:
- <specific style issue> or NONE

SUGGESTIONS:
- <improvement suggestion> or NONE

VERDICT: APPROVE or REQUEST_CHANGES
SUMMARY: <one sentence overall assessment>"""

SUMMARY_SYSTEM_PROMPT = """You are a senior engineer writing the top-level comment of a pull request review.
You are given the PR, the verdict (already decided; do not change it) and the findings.
Write 2-5 sentences of plain Markdown for the PR author: what the change does, the most important
problems to fix (if any), and anything good worth keeping. Do not list every finding; they are shown
separately. No headings."""


class ParseError(ValueError):
    """The model's answer could not be turned into findings."""


# ── JSON PARSING ──────────────────────────
_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.S)

_KEY_ALIASES = {
    "message": ("message", "description", "issue", "comment", "problem", "text", "title"),
    "suggestion": ("suggestion", "fix", "recommendation", "suggested_fix", "remediation"),
    "severity": ("severity", "priority", "level", "impact"),
    "category": ("category", "type", "kind"),
    "line": ("line", "line_number", "lineNumber", "new_line", "start_line"),
}


def extract_json(text: str) -> Any:
    """Find and decode the JSON value in a model answer (bare, fenced, or surrounded by prose)."""
    text = (text or "").strip()
    if not text:
        raise ParseError("empty response")
    candidates = [m.group(1).strip() for m in _FENCE_RE.finditer(text)]
    candidates.append(text)
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            pass
    decoder = json.JSONDecoder()
    for match in re.finditer(r"[{\[]", text):
        try:
            value, _ = decoder.raw_decode(text[match.start():])
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(value, (dict, list)) and value:
            return value
    raise ParseError("no JSON object found in response")


def _pick(raw: dict, field: str) -> Any:
    for key in _KEY_ALIASES[field]:
        if key in raw and raw[key] not in (None, ""):
            return raw[key]
    return None


def coerce_finding(raw: Any, filename: str) -> Finding:
    """Validate one finding dict from the model. Raises ValidationError/ValueError if unusable."""
    if isinstance(raw, str):
        raw = {"message": raw}
    if not isinstance(raw, dict):
        raise ValueError(f"finding is not an object: {raw!r}")
    data = {field: _pick(raw, field) for field in _KEY_ALIASES}
    data["file"] = filename
    data = {k: v for k, v in data.items() if v is not None}
    return Finding.model_validate(data)


def parse_json_response(text: str, filename: str) -> tuple[str, str, list[Finding], int]:
    """Parse a JSON answer into (model_verdict, summary, findings, dropped_count)."""
    value = extract_json(text)
    if isinstance(value, list):
        value = {"findings": value}
    if not isinstance(value, dict):
        raise ParseError("JSON answer is not an object")
    items = None
    for key in ("findings", "issues", "comments", "problems"):
        if key in value:
            items = value[key]
            break
    if items is None:
        if "verdict" not in value:
            raise ParseError("JSON answer has neither findings nor verdict")
        items = []
    if not isinstance(items, list):
        raise ParseError("findings is not a list")

    findings: list[Finding] = []
    dropped = 0
    for raw in items:
        try:
            findings.append(coerce_finding(raw, filename))
        except (ValidationError, ValueError):
            dropped += 1
    return (
        normalize_verdict(value.get("verdict")),
        str(value.get("summary") or "").strip(),
        findings,
        dropped,
    )


# ── LEGACY TEXT PARSING ───────────────────
_SECTION_RE = re.compile(
    r"^\s*[#*_ ]*(BUGS|SECURITY|STYLE|SUGGESTIONS|PERFORMANCE)[*_ ]*:\s*(.*)$", re.I
)
_VERDICT_RE = re.compile(r"^\s*[#*_ ]*VERDICT[*_ ]*:\s*(.+)$", re.I)
_SUMMARY_RE = re.compile(r"^\s*[#*_ ]*SUMMARY[*_ ]*:\s*(.+)$", re.I)
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.*)$")
_LINE_PREFIX_RE = re.compile(r"^(?:line\s*)?L?(\d+)(?:\s*[-–]\s*\d+)?\s*[:.)\-–]\s*(.+)$", re.I)
_UNKNOWN_PREFIX_RE = re.compile(r"^(?:n/?a|unknown|none|-|\?)\s*:\s*", re.I)

_SECTION_DEFAULTS = {
    "BUGS": ("bug", "high"),
    "SECURITY": ("security", "high"),
    "PERFORMANCE": ("performance", "medium"),
    "STYLE": ("style", "low"),
    "SUGGESTIONS": ("style", "low"),
}


def parse_legacy_text(text: str, filename: str) -> tuple[str, str, list[Finding]]:
    """Parse the original BUGS/SECURITY/STYLE/SUGGESTIONS/VERDICT/SUMMARY text format."""
    section = None
    seen_structure = False
    verdict, summary = "COMMENT", ""
    findings: list[Finding] = []

    def add(item: str) -> None:
        item = item.strip().strip("*").strip()
        if not item or item.upper().rstrip(".") in ("NONE", "N/A", "NO ISSUES"):
            return
        line = None
        m = _LINE_PREFIX_RE.match(item)
        if m:
            line, item = int(m.group(1)), m.group(2).strip()
        else:
            item = _UNKNOWN_PREFIX_RE.sub("", item)
        if not item or item.upper().rstrip(".") == "NONE":
            return
        category, severity = _SECTION_DEFAULTS[section]
        findings.append(Finding(file=filename, line=line, severity=severity, category=category, message=item))

    for raw in (text or "").splitlines():
        if m := _VERDICT_RE.match(raw):
            verdict, seen_structure, section = normalize_verdict(m.group(1).strip(" *")), True, None
            continue
        if m := _SUMMARY_RE.match(raw):
            summary, seen_structure, section = m.group(1).strip(), True, None
            continue
        if m := _SECTION_RE.match(raw):
            section, seen_structure = m.group(1).upper(), True
            if m.group(2).strip():
                add(m.group(2))
            continue
        if section and (b := _BULLET_RE.match(raw)):
            add(b.group(1))

    if not seen_structure:
        raise ParseError("response is not in the expected text format")
    return verdict, summary, findings


# ── VERDICT ───────────────────────────────
def derive_verdict(findings: list[Finding], incomplete: bool = False) -> str:
    """Deterministic verdict.

    Any critical/high finding -> REQUEST_CHANGES. Otherwise any finding, or a review that
    did not cover everything (failed or skipped files) -> COMMENT. Otherwise APPROVE.
    """
    if any(f.is_blocking for f in findings):
        return "REQUEST_CHANGES"
    if findings or incomplete:
        return "COMMENT"
    return "APPROVE"


# ── ANALYSIS ──────────────────────────────
def _file_block(file: dict) -> str:
    if file.get("block"):  # caller already rendered the diff (agent mode passes free text)
        return file["block"]
    annotated = annotate_patch(file.get("patch", "")) or file.get("patch", "")
    note = "\n(patch truncated: only the first part of the diff is shown)" if file.get("truncated") else ""
    return (
        f"File: {file['filename']} ({file.get('status', 'modified')}) "
        f"+{file.get('additions', 0)}/-{file.get('deletions', 0)}{note}\n\n{annotated}"
    )


def _invoke_json(llm, messages):
    """Ask for JSON mode on Groq models; other chat models (and test fakes) get a plain call."""
    if getattr(llm, "_llm_type", "") == "groq-chat":
        try:
            return llm.bind(response_format={"type": "json_object"}).invoke(messages)
        except Exception:
            pass  # JSON mode rejected the answer; retry without it and let the parser cope
    return llm.invoke(messages)


def analyze_file(file: dict, llm) -> FileReview:
    """Analyze one changed file. Never raises: failures become a FileReview with parse_mode='error'."""
    name = file["filename"]
    base = dict(
        file=name,
        status=file.get("status", "modified"),
        additions=file.get("additions", 0),
        deletions=file.get("deletions", 0),
        patch=file.get("full_patch") or file.get("patch", ""),
    )
    block = _file_block(file)
    text = ""
    try:
        text = message_text(_invoke_json(llm, [
            SystemMessage(content=JSON_SYSTEM_PROMPT),
            HumanMessage(content=f"Review this change:\n\n{block}"),
        ]))
        _, summary, findings, _ = parse_json_response(text, name)
        return FileReview(**base, verdict=derive_verdict(findings), summary=summary,
                          findings=sort_findings(findings), parse_mode="json")
    except ParseError:
        pass
    except Exception as e:
        return FileReview(**base, parse_mode="error", error=f"LLM error: {e}")

    # Fallback 1: the model answered in the old text format anyway.
    try:
        _, summary, findings = parse_legacy_text(text, name)
        return FileReview(**base, verdict=derive_verdict(findings), summary=summary,
                          findings=sort_findings(findings), parse_mode="text", raw=text)
    except ParseError:
        pass

    # Fallback 2: ask again with the original text prompt.
    try:
        legacy = message_text(llm.invoke([
            SystemMessage(content=LEGACY_SYSTEM_PROMPT),
            HumanMessage(content=f"Review this code change:\n\n{block}\n\n"
                                 "Be specific — mention exact line numbers from the left column."),
        ]))
    except Exception as e:
        return FileReview(**base, parse_mode="error", error=f"LLM error: {e}", raw=text or None)
    try:
        _, summary, findings = parse_legacy_text(legacy, name)
    except ParseError:
        summary, findings = "", []
    return FileReview(**base, verdict=derive_verdict(findings, incomplete=not findings and not summary),
                      summary=summary, findings=sort_findings(findings), parse_mode="text", raw=legacy)


ProgressFn = Callable[[str, int, int], None]


def analyze_files(files: list[dict], llm, concurrency: int = 4,
                  progress: ProgressFn | None = None) -> list[FileReview]:
    """Analyze files in parallel (bounded), keeping the input order."""
    total = len(files)
    if total == 0:
        return []
    results: list[FileReview | None] = [None] * total
    done = 0

    def work(i: int) -> tuple[int, FileReview]:
        return i, analyze_file(files[i], llm)

    with ThreadPoolExecutor(max_workers=max(1, min(concurrency, total))) as pool:
        for i, review in pool.map(work, range(total)):
            results[i] = review
            done += 1
            if progress:
                progress(review.file, done, total)
    return [r for r in results if r is not None]


# ── SUMMARY ───────────────────────────────
def fallback_summary(review: Review) -> str:
    counts = review.severity_counts
    total = sum(counts.values())
    if total == 0:
        text = f"No issues found in {review.files_reviewed} reviewed file(s)."
    else:
        parts = [f"{n} {sev}" for sev, n in counts.items() if n]
        text = f"Found {total} issue(s) across {review.files_reviewed} reviewed file(s): {', '.join(parts)}."
    failed = [f.file for f in review.files if f.parse_mode == "error"]
    if failed:
        text += f" Analysis failed for: {', '.join(failed)}."
    if review.skipped_files:
        text += f" {len(review.skipped_files)} file(s) were not reviewed."
    return text


def write_summary(review: Review, llm) -> str:
    """LLM-written summary of the review; falls back to a deterministic one on any error."""
    findings = sort_findings(review.findings)[:25]
    lines = [
        f"- [{f.severity}/{f.category}] {f.file}:{f.line or '-'} {f.message}" for f in findings
    ] or ["- (no findings)"]
    prompt = (
        f"PR TITLE: {review.pr_title}\n"
        f"PR DESCRIPTION: {review.pr_description[:800]}\n"
        f"FILES REVIEWED: {review.files_reviewed} of {review.total_files}\n"
        f"VERDICT: {review.verdict}\n\nFINDINGS:\n" + "\n".join(lines)
    )
    try:
        text = message_text(llm.invoke([
            SystemMessage(content=SUMMARY_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ])).strip()
        return text or fallback_summary(review)
    except Exception:
        return fallback_summary(review)
