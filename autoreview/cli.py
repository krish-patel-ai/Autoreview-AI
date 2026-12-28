"""Command line interface.

    python -m autoreview review https://github.com/owner/repo/pull/123
    python -m autoreview review <pr_url> --post --max-files 10 --format json

Inside GitHub Actions the PR URL can be left out: it is read from the event payload
(GITHUB_EVENT_PATH), and the findings table is written to the job summary.

Exit codes: 0 ok, 1 findings at or above --fail-on, 2 usage/configuration error,
3 the review or the posting failed.
"""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv

from . import __version__, actions
from .github_client import parse_pr_url, resolve_token
from .llm import MissingAPIKeyError, default_model
from .posting import DEFAULT_MAX_COMMENTS, post_review
from .report import counts_line, step_summary_markdown, to_json, to_markdown
from .review import DEFAULT_MAX_FILES, ReviewError, run_review

EXIT_OK, EXIT_FAIL_ON, EXIT_USAGE, EXIT_ERROR = 0, 1, 2, 3


def _positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="autoreview", description="LLM pull request reviewer.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    r = sub.add_parser("review", help="Review a pull request.")
    r.add_argument("pr_url", nargs="?", help="PR URL or owner/repo#123. Defaults to the PR of the "
                                             "current GitHub Actions run.")
    r.add_argument("--post", action="store_true", help="Post the review to GitHub (needs GITHUB_TOKEN).")
    r.add_argument("--max-files", type=_positive_int, default=DEFAULT_MAX_FILES,
                   help=f"Most files to analyze (default {DEFAULT_MAX_FILES}).")
    r.add_argument("--max-comments", type=int, default=DEFAULT_MAX_COMMENTS,
                   help=f"Most inline comments when posting (default {DEFAULT_MAX_COMMENTS}); the rest "
                        "go into the review body.")
    r.add_argument("--format", choices=("md", "json"), default="md", help="Report format (default md).")
    r.add_argument("--output", "-o", help="Write the report to this file instead of stdout.")
    r.add_argument("--model", default=None, help=f"Groq model (default {default_model()}).")
    r.add_argument("--fail-on", choices=actions.FAIL_ON_CHOICES, default="none",
                   help="Exit with code 1 when there are findings at or above this severity.")
    r.add_argument("--concurrency", type=_positive_int, default=4, help="Files analyzed in parallel.")
    return parser


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def cmd_review(args: argparse.Namespace) -> int:
    pr_url = args.pr_url or actions.pr_url_from_env()
    if not pr_url:
        _log("error: no PR URL given and no pull request event found (GITHUB_EVENT_PATH).")
        return EXIT_USAGE
    if not parse_pr_url(pr_url):
        _log(f"error: not a GitHub PR URL: {pr_url}")
        return EXIT_USAGE
    token = resolve_token()
    if args.post and not token:
        _log("error: --post needs a GitHub token in GITHUB_TOKEN.")
        return EXIT_USAGE

    _log(f"Reviewing {pr_url} ...")

    def progress(name: str, done: int, total: int) -> None:
        _log(f"  [{done}/{total}] analyzed {name}")

    try:
        review = run_review(pr_url, github_token=token, max_files=args.max_files, model=args.model,
                            concurrency=args.concurrency, progress=progress)
    except MissingAPIKeyError as e:
        _log(f"error: {e}")
        return EXIT_USAGE
    except ReviewError as e:
        _log(f"error: {e}")
        return EXIT_ERROR

    _log(f"Verdict: {review.verdict} ({counts_line(review)})")

    post_note = None
    exit_code = EXIT_OK
    review_url = ""
    if args.post:
        if review.files_reviewed == 0:
            post_note = "Nothing to review (no reviewable files); no review posted."
        else:
            try:
                result = post_review(review, max_comments=args.max_comments, github_token=token)
            except Exception as e:  # GitHub API errors: report, but still print the review
                post_note = f"Posting the review failed: {e}"
                exit_code = EXIT_ERROR
            else:
                review_url = result.url
                if result.posted:
                    post_note = (f"Posted a {result.event} review with "
                                 f"{result.inline_comments} inline comment(s).")
                    if result.note:
                        post_note += f" Note: {result.note}."
                else:
                    post_note = result.note
        _log(post_note)

    report = to_json(review) if args.format == "json" else to_markdown(review)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(report)
        _log(f"Report written to {args.output}")
    else:
        sys.stdout.write(report)

    if actions.in_actions():
        actions.write_step_summary(step_summary_markdown(review, post_note))
        counts = review.severity_counts
        actions.set_outputs({
            "verdict": review.verdict,
            "findings": len(review.findings),
            "critical": counts["critical"],
            "high": counts["high"],
            "review_url": review_url,
        })

    if exit_code == EXIT_OK and actions.should_fail(review, args.fail_on):
        _log(f"Failing: findings at or above '{args.fail_on}' severity.")
        exit_code = EXIT_FAIL_ON
    return exit_code


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = build_parser().parse_args(argv)
    if args.command == "review":
        return cmd_review(args)
    return EXIT_USAGE  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
