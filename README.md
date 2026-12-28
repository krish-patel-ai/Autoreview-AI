# AutoReview AI

**An LLM pull request reviewer: give it a GitHub PR URL and it reads the diff file by file, reports bugs, security issues and style problems, and gives an overall verdict. With a token, the agent mode can post the review back to GitHub as inline comments.**

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/agents-LangChain-1C3C3C)
![PyGithub](https://img.shields.io/badge/GitHub%20API-PyGithub-181717?logo=github)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)

[Live demo on Hugging Face Spaces](https://huggingface.co/spaces/Krishp1/Autoreview-AI) (sleeps when idle)

## Two modes

| Mode | Entry point | What happens | Writes to GitHub |
|---|---|---|---|
| **Report** (used by the web UI) | `review_pr_simple()` | Fetches the PR, analyzes up to 8 changed files one at a time, then asks the model for an overall verdict built from the per-file findings | No |
| **Agent** | `review_pr()` | A LangChain tool-calling agent decides which tools to call: fetch, analyze, post inline comments, post the final review | Yes, when a token is given |

```mermaid
flowchart LR
    URL[PR URL] --> F[fetch_pr_diff<br/>PyGithub: metadata + per-file patches]
    F --> A[analyze_diff<br/>one LLM call per file]
    A --> V[Verdict<br/>APPROVE / REQUEST CHANGES]
    A -. agent mode .-> IC[post_inline_comment]
    V -. agent mode .-> OR[post_overall_review]
```

## Design notes

- **Per-file analysis instead of one big prompt.** Early versions truncated the whole diff to a single block; reviewing each file separately keeps context relevant and makes failures local (one bad file does not sink the review).
- **Errors never crash the UI.** Every GitHub or LLM failure is caught and returned as a structured result, so the Streamlit app always has something to show.
- **Bounded input.** Patches are capped per file and the report mode reviews at most 8 files, which keeps latency and token use predictable on large PRs.
- **Unknown review events fall back to `COMMENT`** rather than approving by accident.

## Quick start

**Requirements:** Python 3.10+, a [Groq API key](https://console.groq.com), and optionally a GitHub token (needed for private repos and for posting comments).

```bash
git clone https://github.com/krish-patel-ai/Autoreview-AI.git
cd Autoreview-AI
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "GROQ_API_KEY=your_key_here" > .env

streamlit run app.py      # paste a PR URL in the browser
python main.py            # reviews a sample public PR in the terminal
```

## Project structure

```text
├── app.py        Streamlit UI (report mode)
├── main.py       Agent setup, review_pr() and review_pr_simple()
└── tools.py      GitHub fetch, per-file analysis, comment and review posting tools
```

## Stack

LangChain tool-calling agent · Groq (`openai/gpt-oss-120b`) · PyGithub · Streamlit

## Limitations and roadmap

- Inline comments target a line in the new file; lines outside the diff hunk are rejected by GitHub.
- Large PRs are only partly reviewed (8 files in report mode).
- Next: run as a GitHub Action on `pull_request` events, and add a small evaluation set of PRs with known bugs to measure catch rate.
