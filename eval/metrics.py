"""Scoring findings against labelled bugs.

A labelled bug counts as caught when some finding is within +-tolerance lines of it
(default 2) AND either the category matches or the finding's message/suggestion contains
one of the bug's keywords. Each finding can catch at most one bug.

Metrics:
  catch_rate            caught bugs / labelled bugs
  precision             findings that caught a bug / all findings (all cases). A lower bound:
                        a real issue that was not planted counts against it.
  clean_false_positives findings on clean diffs, total and medium-or-worse
  clean_flagged_rate    share of clean diffs with at least one medium-or-worse finding
  severity_agreement    caught bugs whose finding has exactly the labelled severity
                        (and within one level)
  latency               seconds per case (mean, p50, max)
"""

from __future__ import annotations

import statistics

from autoreview.models import SEVERITY_ORDER, Finding

from .dataset import Case, LabeledBug


def finding_matches(bug: LabeledBug, finding: Finding, tolerance: int = 2) -> bool:
    if finding.line is None or abs(finding.line - bug.line) > tolerance:
        return False
    if finding.category == bug.category:
        return True
    text = f"{finding.message} {finding.suggestion}".lower()
    return any(k.lower() in text for k in bug.keywords)


def match_bugs(bugs: list[LabeledBug], findings: list[Finding],
               tolerance: int = 2) -> dict[int, int]:
    """Greedy one-to-one matching. Returns {bug_index: finding_index}.

    For each bug, the closest unused matching finding is taken (ties: the one whose
    severity is closest to the label).
    """
    used: set[int] = set()
    pairs: dict[int, int] = {}
    for bi, bug in enumerate(bugs):
        candidates = [
            (abs(f.line - bug.line), abs(SEVERITY_ORDER[f.severity] - SEVERITY_ORDER[bug.severity]), fi)
            for fi, f in enumerate(findings)
            if fi not in used and finding_matches(bug, f, tolerance)
        ]
        if candidates:
            fi = min(candidates)[2]
            used.add(fi)
            pairs[bi] = fi
    return pairs


def score_case(case: Case, findings: list[Finding], latency_s: float, error: str | None = None,
               tolerance: int = 2) -> dict:
    pairs = match_bugs(case.bugs, findings, tolerance)
    sev_exact = sum(1 for bi, fi in pairs.items() if findings[fi].severity == case.bugs[bi].severity)
    sev_close = sum(
        1 for bi, fi in pairs.items()
        if abs(SEVERITY_ORDER[findings[fi].severity] - SEVERITY_ORDER[case.bugs[bi].severity]) <= 1
    )
    return {
        "id": case.id,
        "clean": case.clean,
        "bugs": len(case.bugs),
        "caught": len(pairs),
        "missed": [b.label for i, b in enumerate(case.bugs) if i not in pairs],
        "findings": len(findings),
        "matched_findings": len(pairs),
        "unmatched_findings": len(findings) - len(pairs),
        "medium_plus_findings": sum(1 for f in findings if f.severity != "low"),
        "severity_exact": sev_exact,
        "severity_within_one": sev_close,
        "latency_s": round(latency_s, 3),
        "error": error,
        "found": [f.model_dump(exclude={"file"}) for f in findings],
    }


def _ratio(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def aggregate(results: list[dict]) -> dict:
    buggy = [r for r in results if not r["clean"]]
    clean = [r for r in results if r["clean"]]
    total_bugs = sum(r["bugs"] for r in buggy)
    caught = sum(r["caught"] for r in buggy)
    all_findings = sum(r["findings"] for r in results)
    matched = sum(r["matched_findings"] for r in results)
    latencies = [r["latency_s"] for r in results if r["error"] is None]
    return {
        "cases": len(results),
        "buggy_cases": len(buggy),
        "clean_cases": len(clean),
        "labelled_bugs": total_bugs,
        "caught": caught,
        "catch_rate": _ratio(caught, total_bugs),
        "findings": all_findings,
        "precision": _ratio(matched, all_findings),
        "clean_findings": sum(r["findings"] for r in clean),
        "clean_medium_plus_findings": sum(r["medium_plus_findings"] for r in clean),
        "clean_flagged_rate": _ratio(sum(1 for r in clean if r["medium_plus_findings"] > 0), len(clean)),
        "severity_agreement": _ratio(sum(r["severity_exact"] for r in buggy), caught),
        "severity_within_one": _ratio(sum(r["severity_within_one"] for r in buggy), caught),
        "latency_mean_s": round(statistics.mean(latencies), 3) if latencies else None,
        "latency_p50_s": round(statistics.median(latencies), 3) if latencies else None,
        "latency_max_s": round(max(latencies), 3) if latencies else None,
        "errors": sum(1 for r in results if r["error"]),
    }


def _fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float) and value <= 1 and not isinstance(value, bool):
        return f"{value:.0%}"
    return str(value)


def to_markdown(summary: dict, results: list[dict], meta: dict) -> str:
    s = summary
    rows = [
        ("Catch rate", f"{_fmt(s['catch_rate'])} ({s['caught']}/{s['labelled_bugs']})"),
        ("Precision (lower bound)", f"{_fmt(s['precision'])} of {s['findings']} findings"),
        ("Clean diffs flagged (medium+)", f"{_fmt(s['clean_flagged_rate'])} of {s['clean_cases']}"),
        ("Findings on clean diffs", f"{s['clean_findings']} ({s['clean_medium_plus_findings']} medium+)"),
        ("Severity agreement (exact / within one)",
         f"{_fmt(summary['severity_agreement'])} / {_fmt(summary['severity_within_one'])}"),
        ("Latency per case (mean / p50 / max)",
         f"{summary['latency_mean_s']}s / {summary['latency_p50_s']}s / {summary['latency_max_s']}s"),
        ("Errors", str(summary["errors"])),
    ]
    out = [
        "# AutoReview eval",
        "",
        f"Model `{meta.get('model', '')}` · {summary['cases']} cases · "
        f"tolerance ±{meta.get('tolerance', 2)} lines · {meta.get('timestamp', '')}",
        "",
        "| Metric | Value |",
        "|---|---|",
        *[f"| {k} | {v} |" for k, v in rows],
        "",
        "## Per case",
        "",
        "| Case | Bugs | Caught | Findings | Missed | Latency |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        missed = "; ".join(r["missed"]) or ("(clean)" if r["clean"] else "-")
        if r["error"]:
            missed = f"error: {r['error']}"
        out.append(f"| {r['id']} | {r['bugs']} | {r['caught']} | {r['findings']} | {missed} "
                   f"| {r['latency_s']}s |")
    return "\n".join(out) + "\n"
