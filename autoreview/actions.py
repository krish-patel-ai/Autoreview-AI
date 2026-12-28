"""GitHub Actions integration: event payload, job summary, step outputs, fail-on threshold."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Mapping

from .models import Review

FAIL_ON_CHOICES = ("none", "high", "critical")


def in_actions(env: Mapping[str, str] | None = None) -> bool:
    env = os.environ if env is None else env
    return env.get("GITHUB_ACTIONS") == "true"


def load_event(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, dict) else {}


def pr_url_from_event(event: dict, repository: str | None = None,
                      server_url: str = "https://github.com") -> str | None:
    """PR URL from a pull_request / pull_request_target / issue_comment event payload."""
    pr = event.get("pull_request")
    if isinstance(pr, dict):
        if pr.get("html_url"):
            return pr["html_url"]
        number = pr.get("number") or event.get("number")
    elif isinstance(event.get("issue"), dict) and event["issue"].get("pull_request"):
        number = event["issue"].get("number")  # a comment on a PR
    else:
        return None
    repo = repository or (event.get("repository") or {}).get("full_name")
    if not number or not repo:
        return None
    return f"{server_url.rstrip('/')}/{repo}/pull/{number}"


def pr_url_from_env(env: Mapping[str, str] | None = None) -> str | None:
    """PR URL for the current workflow run, read from GITHUB_EVENT_PATH."""
    env = os.environ if env is None else env
    path = env.get("GITHUB_EVENT_PATH")
    if not path or not os.path.isfile(path):
        return None
    try:
        event = load_event(path)
    except (OSError, ValueError):
        return None
    return pr_url_from_event(event, env.get("GITHUB_REPOSITORY"),
                             env.get("GITHUB_SERVER_URL") or "https://github.com")


def write_step_summary(markdown: str, env: Mapping[str, str] | None = None) -> bool:
    """Append Markdown to the job summary. Returns False when not running in Actions."""
    env = os.environ if env is None else env
    path = env.get("GITHUB_STEP_SUMMARY")
    if not path:
        return False
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(markdown if markdown.endswith("\n") else markdown + "\n")
    return True


def set_outputs(outputs: dict, env: Mapping[str, str] | None = None) -> bool:
    """Write step outputs to $GITHUB_OUTPUT (multi-line safe)."""
    env = os.environ if env is None else env
    path = env.get("GITHUB_OUTPUT")
    if not path:
        return False
    with open(path, "a", encoding="utf-8") as fh:
        for key, value in outputs.items():
            text = str(value)
            if "\n" in text:
                delim = f"EOF_{uuid.uuid4().hex}"
                fh.write(f"{key}<<{delim}\n{text}\n{delim}\n")
            else:
                fh.write(f"{key}={text}\n")
    return True


def should_fail(review: Review, fail_on: str) -> bool:
    """fail_on=high fails on any critical or high finding; critical only on critical; none never."""
    counts = review.severity_counts
    if fail_on == "critical":
        return counts["critical"] > 0
    if fail_on == "high":
        return counts["critical"] + counts["high"] > 0
    return False
