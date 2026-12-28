"""FastAPI service.

    uvicorn autoreview.api:app --port 8000

GET  /health  liveness + what is configured
POST /review  {"pr_url": "...", "post": false, "max_files": 8} -> structured review

The GitHub token comes only from the server's GITHUB_TOKEN environment variable; requests
cannot pass a token. If AUTOREVIEW_API_KEY is set, POST /review requires a matching
X-API-Key header (recommended whenever GITHUB_TOKEN can post).
"""

from __future__ import annotations

import hmac
import os
from collections.abc import Callable
from dataclasses import dataclass

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, field_validator

from . import __version__
from .github_client import parse_pr_url
from .llm import MissingAPIKeyError, default_model
from .models import Finding, Review, sort_findings
from .posting import DEFAULT_MAX_COMMENTS, PostResult, post_review
from .review import ReviewError, run_review

load_dotenv()


# ── SETTINGS & DEPENDENCIES ───────────────
@dataclass
class Settings:
    github_token: str | None
    api_key: str | None
    max_comments: int = DEFAULT_MAX_COMMENTS


def get_settings() -> Settings:
    return Settings(
        github_token=os.environ.get("GITHUB_TOKEN") or None,
        api_key=os.environ.get("AUTOREVIEW_API_KEY") or None,
        max_comments=int(os.environ.get("AUTOREVIEW_MAX_COMMENTS", DEFAULT_MAX_COMMENTS)),
    )


Reviewer = Callable[..., Review]
Poster = Callable[..., PostResult]


def get_reviewer() -> Reviewer:
    return run_review


def get_poster() -> Poster:
    return post_review


def require_api_key(x_api_key: str | None = Header(default=None),
                    settings: Settings = Depends(get_settings)) -> None:
    if settings.api_key and not hmac.compare_digest(x_api_key or "", settings.api_key):
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key header.")


# ── SCHEMAS ───────────────────────────────
class ReviewRequest(BaseModel):
    pr_url: str = Field(..., examples=["https://github.com/octocat/Hello-World/pull/1"])
    post: bool = Field(False, description="Post the review to GitHub with the server's GITHUB_TOKEN.")
    max_files: int = Field(8, ge=1, le=50, description="Most changed files to analyze.")
    model: str | None = Field(None, description="Groq model; defaults to the server's AUTOREVIEW_MODEL.")

    @field_validator("pr_url")
    @classmethod
    def _valid_url(cls, v: str) -> str:
        if not parse_pr_url(v):
            raise ValueError("not a GitHub PR URL (expected https://github.com/owner/repo/pull/123)")
        return v.strip()


class PRInfo(BaseModel):
    url: str
    owner: str
    repo: str
    number: int
    title: str
    head_branch: str
    base_branch: str
    head_sha: str
    additions: int
    deletions: int
    total_files: int


class FileResult(BaseModel):
    file: str
    verdict: str
    summary: str
    findings: int
    parse_mode: str
    error: str | None = None


class ReviewResponse(BaseModel):
    pr: PRInfo
    verdict: str
    summary: str
    severity_counts: dict[str, int]
    findings: list[Finding]
    files_reviewed: int
    files: list[FileResult]
    skipped_files: list[str]
    model: str
    posted: bool = False
    posted_event: str | None = None
    review_url: str | None = None
    post_note: str | None = None


class Health(BaseModel):
    status: str
    version: str
    model: str
    llm_configured: bool
    github_token_configured: bool


def to_response(review: Review) -> ReviewResponse:
    return ReviewResponse(
        pr=PRInfo(url=review.pr_url, owner=review.owner, repo=review.repo, number=review.pr_number,
                  title=review.pr_title, head_branch=review.head_branch, base_branch=review.base_branch,
                  head_sha=review.head_sha, additions=review.additions, deletions=review.deletions,
                  total_files=review.total_files),
        verdict=review.verdict,
        summary=review.summary,
        severity_counts=review.severity_counts,
        findings=sort_findings(review.findings),
        files_reviewed=review.files_reviewed,
        files=[FileResult(file=f.file, verdict=f.verdict, summary=f.summary, findings=len(f.findings),
                          parse_mode=f.parse_mode, error=f.error) for f in review.files],
        skipped_files=review.skipped_files,
        model=review.model,
    )


# ── APP ───────────────────────────────────
app = FastAPI(
    title="AutoReview AI",
    version=__version__,
    description="LLM pull request reviewer: structured findings, verdict and optional posting to GitHub.",
)


@app.get("/health", response_model=Health)
def health(settings: Settings = Depends(get_settings)) -> Health:
    return Health(
        status="ok",
        version=__version__,
        model=default_model(),
        llm_configured=bool(os.environ.get("GROQ_API_KEY")),
        github_token_configured=bool(settings.github_token),
    )


@app.post("/review", response_model=ReviewResponse, dependencies=[Depends(require_api_key)])
def review(
    req: ReviewRequest,
    settings: Settings = Depends(get_settings),
    reviewer: Reviewer = Depends(get_reviewer),
    poster: Poster = Depends(get_poster),
) -> ReviewResponse:
    # Sync endpoint: FastAPI runs it in a worker thread, so slow LLM calls don't block the loop.
    if req.post and not settings.github_token:
        raise HTTPException(status_code=400, detail="Posting needs GITHUB_TOKEN to be set on the server.")
    try:
        result = reviewer(req.pr_url, github_token=settings.github_token, max_files=req.max_files,
                          model=req.model)
    except MissingAPIKeyError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except ReviewError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e

    response = to_response(result)
    if req.post:
        if result.files_reviewed == 0:
            response.post_note = "Nothing to review; no review posted."
        else:
            try:
                posted = poster(result, max_comments=settings.max_comments,
                                github_token=settings.github_token)
            except Exception as e:  # the review itself succeeded; report the posting error with it
                response.post_note = f"Posting failed: {e}"
            else:
                response.posted = posted.posted
                response.posted_event = posted.event or None
                response.review_url = posted.url or None
                response.post_note = posted.note or None
    return response
