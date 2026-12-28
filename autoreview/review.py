"""The review pipeline: fetch -> per-file structured analysis -> verdict -> summary."""

from __future__ import annotations

from .analyzer import ProgressFn, analyze_files, derive_verdict, fallback_summary, write_summary
from .github_client import fetch_pr_data
from .llm import default_model, get_llm
from .models import Review

DEFAULT_MAX_FILES = 8

_DOC_SUFFIXES = (".md", ".rst", ".txt", ".adoc")


class ReviewError(RuntimeError):
    """The PR could not be fetched (bad URL, not found, no access, network)."""


def select_files(files: list[dict], max_files: int) -> tuple[list[dict], list[dict]]:
    """Pick which files get an LLM call when a PR has more than max_files.

    Code files come before docs, larger changes before smaller ones. The picked files
    keep the PR's original order.
    """
    if max_files <= 0 or len(files) <= max_files:
        return list(files), []
    ranked = sorted(
        range(len(files)),
        key=lambda i: (
            files[i]["filename"].lower().endswith(_DOC_SUFFIXES),
            -(files[i].get("additions", 0) + files[i].get("deletions", 0)),
        ),
    )
    keep = set(ranked[:max_files])
    chosen = [f for i, f in enumerate(files) if i in keep]
    rest = [f for i, f in enumerate(files) if i not in keep]
    return chosen, rest


def review_from_data(data: dict, llm, max_files: int = DEFAULT_MAX_FILES, concurrency: int = 4,
                     progress: ProgressFn | None = None, model: str = "",
                     summarize: bool = True) -> Review:
    """Run analysis on already-fetched PR data (see github_client.fetch_pr_data)."""
    chosen, rest = select_files(data.get("files", []), max_files)
    file_reviews = analyze_files(chosen, llm, concurrency=concurrency, progress=progress)

    skipped = list(data.get("skipped_files", []))
    skipped += [f"{f['filename']} (over the {max_files}-file limit)" for f in rest]

    review = Review(
        pr_url=data.get("pr_url", ""),
        owner=data.get("owner", ""),
        repo=data.get("repo", ""),
        pr_number=data.get("pr_number", 0),
        pr_title=data.get("pr_title", ""),
        pr_description=data.get("pr_description", ""),
        base_branch=data.get("base_branch", ""),
        head_branch=data.get("head_branch", ""),
        head_sha=data.get("head_sha", ""),
        additions=data.get("additions", 0),
        deletions=data.get("deletions", 0),
        total_files=data.get("total_files", len(data.get("files", []))),
        model=model,
        files=file_reviews,
        skipped_files=skipped,
    )
    incomplete = bool(rest) or any(fr.parse_mode == "error" for fr in file_reviews)
    review.verdict = derive_verdict(review.findings, incomplete=incomplete)
    if summarize and file_reviews:
        review.summary = write_summary(review, llm)
    else:
        review.summary = fallback_summary(review)
    return review


def run_review(pr_url: str, github_token: str | None = None, max_files: int = DEFAULT_MAX_FILES,
               model: str | None = None, llm=None, concurrency: int = 4,
               progress: ProgressFn | None = None) -> Review:
    """Fetch and review a PR. Raises ReviewError if the PR cannot be fetched and
    MissingAPIKeyError if no LLM is given and GROQ_API_KEY is not set."""
    model_name = model or default_model()
    if llm is None:
        llm = get_llm(model_name)  # fail fast on a missing key, before any GitHub call
    data = fetch_pr_data(pr_url, github_token)
    if not data["success"]:
        raise ReviewError(data["error"])
    return review_from_data(data, llm, max_files=max_files, concurrency=concurrency,
                            progress=progress, model=model_name)
