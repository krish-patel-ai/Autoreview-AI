# AutoReview AI

**An LLM pull request reviewer: give it a GitHub PR URL and it reads the diff file by file, reports bugs, security issues, performance and style problems as structured findings, and derives an overall verdict. It runs as a GitHub Action on every PR and posts one review with inline comments on the changed lines.**

[![CI](https://github.com/krish-patel-ai/Autoreview-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/krish-patel-ai/Autoreview-AI/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/agents-LangChain-1C3C3C)
![PyGithub](https://img.shields.io/badge/GitHub%20API-PyGithub-181717?logo=github)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)

[Live demo on Hugging Face Spaces](https://huggingface.co/spaces/Krishp1/Autoreview-AI) (sleeps when idle)

## Ways to run it

| Mode | Entry point | What happens | Writes to GitHub |
|---|---|---|---|
| **GitHub Action** | `action.yml` | Runs on every PR, posts one review with batched inline comments, writes a findings table to the job summary | Yes |
| **CLI** | `python -m autoreview review <url>` | Prints a Markdown or JSON report; `--post` posts the review | With `--post` |
| **Web UI** | `streamlit run app.py` | Report view: verdict, severity counts, findings per file, Markdown/JSON download | No |
| **API** | `uvicorn autoreview.api:app` | `POST /review` returns the structured review | With `"post": true` and a server token |
| **Agent** | `main.review_pr()` | A LangChain tool-calling agent decides which tools to call: fetch, analyze, comment, post | Yes, when a token is given |

The first four share one pipeline (`autoreview.review.run_review`); `review_pr_simple()` in `main.py` wraps it and keeps its original return shape.

```mermaid
flowchart LR
    URL[PR URL or Actions event] --> F[fetch_pr_data<br/>PyGithub: metadata + per-file patches]
    F --> A[analyze_file<br/>one LLM call per file, JSON findings]
    A --> V[derive_verdict<br/>deterministic from severities]
    V --> S[write_summary<br/>LLM-written overview]
    S --> R[Report<br/>Markdown / JSON / UI / job summary]
    S -. --post .-> M[diff_utils<br/>which lines GitHub accepts]
    M -.-> P[create_review<br/>one review, batched inline comments]
```

## Structured findings

Each changed file gets one LLM call. The diff is sent with **new-file line numbers in a left column**, and the model answers with JSON:

```json
{
  "verdict": "REQUEST_CHANGES",
  "summary": "Builds SQL from user input.",
  "findings": [
    {"line": 14, "severity": "critical", "category": "security",
     "message": "name is interpolated into the SQL string (SQL injection).",
     "suggestion": "Use a parameterized query: conn.execute('... LIKE ?', (f'%{name}%',))"}
  ]
}
```

- Findings are validated with pydantic (`autoreview/models.py`): `file`, `line` (new-file line or `null`), `severity` (critical/high/medium/low), `category` (bug/security/performance/style), `message`, `suggestion`. Common model variations (`"Major"`, `"L42"`, `"42-45"`, `description`/`fix` keys) are normalized; invalid findings are dropped one by one instead of failing the file.
- The parser accepts bare JSON, fenced JSON or JSON inside prose. If no JSON can be parsed, it falls back to the original `BUGS / SECURITY / STYLE / SUGGESTIONS / VERDICT` text format: first by parsing the answer it already has, then by asking again with the text prompt. If that also fails, the raw answer is kept and shown.
- **The verdict is deterministic**: any critical or high finding gives `REQUEST_CHANGES`; otherwise any finding, a failed file or files left out by `--max-files` give `COMMENT`; a fully reviewed PR with no findings gives `APPROVE`. The model only writes the summary text.
- Files are analyzed in parallel (4 at a time by default). When a PR has more files than `max_files`, code files and larger changes are picked first; lock files, minified files and files without a textual diff are skipped and listed.

## Inline comments that GitHub accepts

GitHub only accepts an inline review comment on a line that is in the PR diff (an added or context line inside a hunk). `autoreview/diff_utils.py` parses each file's unified diff (multiple hunks, deletions, `\ No newline at end of file`, new and deleted files) into the set of commentable new-file lines. When posting:

- findings on commentable lines become inline comments; several findings on the same line are merged into one comment;
- findings on lines outside the diff, or with no line, go into the review body instead of making GitHub reject the review;
- duplicates are dropped and inline comments are capped (`--max-comments`, default 20, most severe first; the rest go into the body);
- everything is posted as **one** review with `pr.create_review(body, event, comments=[...])` against the reviewed commit;
- automation **never approves**: an `APPROVE` verdict is posted as `COMMENT`;
- if GitHub still answers 422 (for example `REQUEST_CHANGES` on your own PR), the review is retried as `COMMENT` and/or with the comments folded into the body, so a review is still posted;
- re-running the job on a commit that already has an AutoReview review does not post a second one.

## GitHub Action

### In this repository

`.github/workflows/autoreview.yml` runs the local action (`uses: ./`) on `pull_request` (`opened`, `synchronize`, `reopened`) with `permissions: contents: read, pull-requests: write`. Add a repository secret named `GROQ_API_KEY` to turn it on. Without the secret (fork PRs, Dependabot PRs) the job skips itself with a notice.

### In your own repository

```yaml
# .github/workflows/autoreview.yml
name: AutoReview
on:
  pull_request:
    types: [opened, synchronize, reopened]
permissions:
  contents: read
  pull-requests: write
jobs:
  review:
    runs-on: ubuntu-latest
    steps:
      - uses: krish-patel-ai/Autoreview-AI@main
        with:
          groq_api_key: ${{ secrets.GROQ_API_KEY }}
          # optional:
          # max_files: "8"
          # max_comments: "20"
          # fail_on: high        # none | high | critical: fail the check on findings at that level
          # model: openai/gpt-oss-120b
          # post: "false"        # only write the job summary
```

No checkout step is needed: the action reads the diff through the GitHub API. Inputs: `groq_api_key` (required), `github_token` (default `${{ github.token }}`), `max_files`, `max_comments`, `fail_on`, `model`, `post`, `pr_url`. Outputs: `verdict`, `findings`, `review_url`. Each run also writes the verdict, severity counts and the findings table to the job summary.

### Why `pull_request` and not `pull_request_target`

`pull_request_target` runs with the base repository's secrets and a write token even for PRs from forks. Combined with checking out or running code from the PR, that lets untrusted code read the secrets. With `pull_request`, fork PRs get no secrets and a read-only token, so the workflow skips the review instead. The reviewer itself only reads the diff through the API and never runs, imports or installs code from the PR. Inputs reach the action's shell through environment variables, never by `${{ }}` interpolation into the script.

## CLI

```bash
pip install -r requirements.txt   # or: pip install -c requirements.txt .
export GROQ_API_KEY=...           # GITHUB_TOKEN too for private repos or --post

python -m autoreview review https://github.com/owner/repo/pull/123
python -m autoreview review owner/repo#123 --format json -o review.json
python -m autoreview review https://github.com/owner/repo/pull/123 --post --max-files 10 --fail-on high
```

Inside GitHub Actions the URL can be left out; it is read from the event payload (`GITHUB_EVENT_PATH`, `GITHUB_REPOSITORY`). Exit codes: `0` ok, `1` findings at or above `--fail-on`, `2` usage or configuration error (bad URL, no key, `--post` without a token), `3` fetch or posting failed.

## API

```bash
uvicorn autoreview.api:app --port 8000     # docs at http://localhost:8000/docs
curl localhost:8000/health
curl -X POST localhost:8000/review -H 'content-type: application/json' \
     -d '{"pr_url": "https://github.com/owner/repo/pull/123", "max_files": 8}'
```

`POST /review` takes `{pr_url, post?: bool, max_files?: 1-50, model?}` and returns the verdict, summary, severity counts, findings, per-file results, skipped files and whether a review was posted. Invalid URLs are rejected with 422, a missing `GROQ_API_KEY` gives 503, and a PR that cannot be fetched gives 502.

The GitHub token comes **only from the server's `GITHUB_TOKEN` environment variable**; tokens in request bodies are ignored, so callers cannot make the server act with someone else's credentials. `"post": true` needs that variable (400 otherwise). Set `AUTOREVIEW_API_KEY` to require a matching `X-API-Key` header on `POST /review`; do this whenever the server token can post.

## Design notes

- **Per-file analysis instead of one big prompt.** Early versions truncated the whole diff to a single block; reviewing each file separately keeps context relevant and makes failures local (one bad file does not sink the review).
- **Numbers from the diff, not from the model's guess.** Showing new-file line numbers next to every diff line, and checking findings against the parsed hunks, is what makes inline comments land on the right line.
- **Errors never crash the UI.** Every GitHub or LLM failure is caught and returned as a structured result (a failed file is marked and listed), so the Streamlit app always has something to show.
- **Bounded input.** Patches are capped per file (cut at a line boundary) and the number of analyzed files is limited, which keeps latency and token use predictable on large PRs.
- **The GitHub token never reaches the LLM.** It is held in a `ContextVar` for the current review, never placed in a prompt or a tool argument.
- **Nothing is built at import time.** The Groq client and the agent are created lazily, so every module imports (and the tests run) without API keys.

## Quick start

**Requirements:** Python 3.10+ (3.11 in CI and Docker), a [Groq API key](https://console.groq.com), and optionally a GitHub token (needed for private repos and for posting reviews).

```bash
git clone https://github.com/krish-patel-ai/Autoreview-AI.git
cd Autoreview-AI
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # then set GROQ_API_KEY

streamlit run app.py      # paste a PR URL in the browser
python main.py            # reviews a sample public PR in the terminal
```

### Docker

```bash
cp .env.example .env      # set GROQ_API_KEY (and GITHUB_TOKEN if needed)
docker compose up --build
# UI:  http://localhost:8501
# API: http://localhost:8000/docs
```

One image (Python 3.11 slim, non-root user) serves both: Streamlit by default, uvicorn for the `api` service. Both have health checks.

## Tests

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -q
```

The tests never call Groq or GitHub: PyGithub is replaced with mocks and the LLM with a fake that returns scripted answers. They cover PR URL parsing, token resolution order, `fetch_pr_data` and `format_pr_data`, JSON parsing and the text fallback, verdict rules, diff parsing on multi-hunk patches, comment placement, batching, deduplication and the 422 retries, the agent tools' input parsing and event fallback, the CLI and Actions integration (event payload, job summary, outputs, `--fail-on`), the API with dependencies overridden, the eval scoring, and the static safety properties of `action.yml` and the workflow. Streamlit UI tests run when Streamlit is installed and are skipped in CI. GitHub Actions runs lint, tests, an install check of the action package and a Docker build on every push and PR.

## Evaluation

`eval/cases/` holds 14 small synthetic PR diffs: 10 with planted, labelled bugs (SQL injection, hardcoded token, disabled TLS verification, off-by-one, missing `await`, mutable default argument, unchecked `None`, file handle leak, `is` comparison with a string literal, shell command injection, path traversal) and 4 clean diffs that look risky but are correct (parameterized query, context manager refactor, tests, a pure refactor).

```bash
export GROQ_API_KEY=...
python -m eval.run                       # all cases, default model
python -m eval.run --model llama-3.3-70b-versatile --cases sql_injection off_by_one
```

It runs the structured analyzer on each case and writes `eval/results/<timestamp>_<model>.json` and `.md` with:

- **catch rate**: a labelled bug counts as caught when a finding is within ±2 lines and the category matches or the message mentions one of the bug's keywords;
- **precision**: findings that caught a bug / all findings (a lower bound, since a real but unplanted issue counts against it);
- **false positives on clean diffs**: total findings and the share of clean diffs flagged with a medium-or-worse finding;
- **severity agreement** with the labels (exact and within one level);
- **latency** per case.

No results are checked in; run the command above with your key to produce the table.

## Project structure

```text
├── action.yml               Composite GitHub Action (setup-python 3.11, install, run the CLI)
├── app.py                   Streamlit UI (report mode)
├── main.py                  Agent setup, review_pr() and review_pr_simple()
├── tools.py                 LangChain tools for agent mode (comments queued into one review)
├── autoreview/
│   ├── github_client.py     PR URL parsing, token resolution, fetch_pr_data / format_pr_data
│   ├── diff_utils.py        Unified diff parsing, commentable lines, line-numbered diffs
│   ├── analyzer.py          Per-file JSON analysis, parsing + text fallback, verdict, summary
│   ├── models.py            Finding / FileReview / Review (pydantic)
│   ├── review.py            Pipeline: fetch -> analyze -> verdict -> summary
│   ├── posting.py           One GitHub review with batched, deduplicated inline comments
│   ├── report.py            Markdown / JSON / job summary rendering
│   ├── actions.py           GitHub Actions event payload, outputs, step summary, fail-on
│   ├── cli.py               python -m autoreview review ...
│   ├── api.py               FastAPI service
│   └── llm.py               Lazy ChatGroq construction
├── eval/                    Synthetic cases with planted bugs, metrics, runner
├── tests/                   pytest suite (no network)
├── .github/workflows/       ci.yml (lint, tests, docker build), autoreview.yml (reviews PRs)
├── Dockerfile, docker-compose.yml
└── requirements.txt, requirements-dev.txt, pyproject.toml
```

## Stack

LangChain 0.2 · Groq (`openai/gpt-oss-120b` by default, set `AUTOREVIEW_MODEL` to change) · PyGithub · pydantic · Streamlit · FastAPI · GitHub Actions

## Limitations and roadmap

- Large PRs are only partly reviewed (8 files by default, patches capped at 3,000 characters per file); the files left out are listed in the report.
- Each file is reviewed on its own, so issues that span files (a changed function signature and its callers) can be missed.
- The model only sees the diff, not the rest of the repository.
- Each push to a PR gets a new review; older AutoReview reviews are not updated or resolved.
- Next: give the model surrounding file context for each hunk, update the previous review instead of adding a new one, and track eval results over time to compare models and prompts.
