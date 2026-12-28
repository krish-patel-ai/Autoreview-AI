"""Pydantic models for structured review output."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field, field_validator

Severity = Literal["critical", "high", "medium", "low"]
Category = Literal["bug", "security", "performance", "style"]
Verdict = Literal["APPROVE", "REQUEST_CHANGES", "COMMENT"]

SEVERITY_ORDER: dict[str, int] = {"critical": 0, "high": 1, "medium": 2, "low": 3}

_SEVERITY_ALIASES = {
    "critical": "critical", "blocker": "critical", "severe": "critical", "fatal": "critical",
    "high": "high", "major": "high", "error": "high", "important": "high",
    "medium": "medium", "moderate": "medium", "warning": "medium", "warn": "medium", "normal": "medium",
    "low": "low", "minor": "low", "nit": "low", "nitpick": "low", "info": "low", "trivial": "low",
    "suggestion": "low",
}

_CATEGORY_ALIASES = {
    "bug": "bug", "bugs": "bug", "logic": "bug", "correctness": "bug", "error": "bug", "reliability": "bug",
    "security": "security", "vulnerability": "security", "secret": "security", "auth": "security",
    "performance": "performance", "perf": "performance", "efficiency": "performance",
    "style": "style", "readability": "style", "maintainability": "style", "naming": "style",
    "documentation": "style", "docs": "style", "best practice": "style", "best-practice": "style",
    "suggestion": "style", "suggestions": "style", "design": "style", "testing": "style",
}


def normalize_severity(value: Any) -> str:
    """Map free-form severities from the model onto the four allowed levels."""
    key = str(value or "").strip().lower()
    return _SEVERITY_ALIASES.get(key, "medium")


def normalize_category(value: Any) -> str:
    """Map free-form categories from the model onto the four allowed categories."""
    key = str(value or "").strip().lower().replace("_", " ")
    if key in _CATEGORY_ALIASES:
        return _CATEGORY_ALIASES[key]
    for word, category in _CATEGORY_ALIASES.items():
        if word in key:
            return category
    return "bug"


def normalize_line(value: Any) -> int | None:
    """Accept 42, "42", "L42", "42-45" or "line 42"; anything else becomes None."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, float):
        return int(value) if value > 0 else None
    match = re.search(r"\d+", str(value))
    if not match:
        return None
    line = int(match.group())
    return line if line > 0 else None


def normalize_verdict(value: Any) -> str:
    key = str(value or "").strip().upper().replace(" ", "_").replace("-", "_")
    if key in ("APPROVE", "APPROVED", "LGTM"):
        return "APPROVE"
    if key in ("REQUEST_CHANGES", "CHANGES_REQUESTED", "REJECT"):
        return "REQUEST_CHANGES"
    return "COMMENT"


class Finding(BaseModel):
    """One review finding. `line` is a line number in the new version of the file, or None."""

    file: str
    line: int | None = None
    severity: Severity = "medium"
    category: Category = "bug"
    message: str
    suggestion: str = ""

    @field_validator("severity", mode="before")
    @classmethod
    def _severity(cls, v: Any) -> str:
        return normalize_severity(v)

    @field_validator("category", mode="before")
    @classmethod
    def _category(cls, v: Any) -> str:
        return normalize_category(v)

    @field_validator("line", mode="before")
    @classmethod
    def _line(cls, v: Any) -> int | None:
        return normalize_line(v)

    @field_validator("message", mode="before")
    @classmethod
    def _message(cls, v: Any) -> str:
        text = str(v or "").strip()
        if not text:
            raise ValueError("message must not be empty")
        return text

    @field_validator("suggestion", mode="before")
    @classmethod
    def _suggestion(cls, v: Any) -> str:
        return "" if v is None else str(v).strip()

    @property
    def is_blocking(self) -> bool:
        return self.severity in ("critical", "high")


class FileReview(BaseModel):
    """The analysis of a single changed file."""

    file: str
    status: str = "modified"
    additions: int = 0
    deletions: int = 0
    verdict: Verdict = "COMMENT"
    summary: str = ""
    findings: list[Finding] = Field(default_factory=list)
    # json: structured output parsed; text: fell back to the old text format; error: analysis failed
    parse_mode: Literal["json", "text", "error"] = "json"
    raw: str | None = None
    error: str | None = None
    # Full patch, kept so posting can check which lines GitHub accepts. Not serialized.
    patch: str = Field(default="", exclude=True, repr=False)


class Review(BaseModel):
    """A whole pull request review."""

    pr_url: str
    owner: str = ""
    repo: str = ""
    pr_number: int = 0
    pr_title: str = ""
    pr_description: str = ""
    base_branch: str = ""
    head_branch: str = ""
    head_sha: str = ""
    additions: int = 0
    deletions: int = 0
    total_files: int = 0
    model: str = ""
    verdict: Verdict = "COMMENT"
    summary: str = ""
    files: list[FileReview] = Field(default_factory=list)
    skipped_files: list[str] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def files_reviewed(self) -> int:
        return len(self.files)

    @property
    def findings(self) -> list[Finding]:
        return [f for fr in self.files for f in fr.findings]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def severity_counts(self) -> dict[str, int]:
        counts = {s: 0 for s in SEVERITY_ORDER}
        for f in self.findings:
            counts[f.severity] += 1
        return counts


def sort_findings(findings: list[Finding]) -> list[Finding]:
    """Most severe first, then by file and line."""
    return sorted(findings, key=lambda f: (SEVERITY_ORDER[f.severity], f.file, f.line or 0))
