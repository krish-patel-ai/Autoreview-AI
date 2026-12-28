# app.py — Streamlit UI for AutoReview AI (report mode: reviews a PR, never posts to GitHub)

from __future__ import annotations

import html

import streamlit as st
from dotenv import load_dotenv

from autoreview import DEFAULT_MODEL
from autoreview.github_client import parse_pr_url
from autoreview.llm import MissingAPIKeyError, default_model
from autoreview.models import Review, sort_findings
from autoreview.report import VERDICT_LABEL, to_json, to_markdown
from autoreview.review import ReviewError, run_review

load_dotenv()

# ── PAGE CONFIG ───────────────────────────
st.set_page_config(page_title="AutoReview AI", page_icon="🔎", layout="wide")

SEVERITY_COLOR = {"critical": "#b42318", "high": "#c4320a", "medium": "#b54708", "low": "#475467"}
SEVERITY_ST = {"critical": "red", "high": "orange", "medium": "violet", "low": "gray"}
VERDICT_COLOR = {"APPROVE": "#067647", "COMMENT": "#175cd3", "REQUEST_CHANGES": "#b42318"}
MODELS = [DEFAULT_MODEL, "openai/gpt-oss-20b", "llama-3.3-70b-versatile"]
EXAMPLES = [
    "https://github.com/langchain-ai/langchain/pull/1",
    "https://github.com/octocat/Hello-World/pull/1",
]

st.markdown(
    """
    <style>
      .ar-pill {display:inline-block;padding:2px 10px;border-radius:999px;color:#fff;
                font-size:0.78rem;font-weight:600;letter-spacing:.02em;vertical-align:middle}
      .ar-verdict {font-size:0.95rem;padding:4px 14px}
      .ar-card {border:1px solid rgba(128,128,128,.25);border-radius:12px;padding:16px 20px;margin-bottom:8px}
      .ar-card h3 {margin:0 0 6px 0}
      .ar-meta {color:rgba(128,128,128,1);font-size:0.9rem}
      .ar-meta code {font-size:0.85rem}
      .ar-add {color:#067647;font-weight:600} .ar-del {color:#b42318;font-weight:600}
      .ar-finding {border-left:4px solid;border-radius:6px;padding:8px 12px;margin:8px 0;
                   background:rgba(128,128,128,.06)}
      .ar-finding .ar-head {font-size:0.85rem;margin-bottom:4px}
      .ar-finding .ar-sugg {font-size:0.9rem;margin-top:4px;opacity:.9}
    </style>
    """,
    unsafe_allow_html=True,
)


def pill(text: str, color: str, extra: str = "") -> str:
    return f'<span class="ar-pill {extra}" style="background:{color}">{html.escape(text)}</span>'


# ── SIDEBAR ───────────────────────────────
with st.sidebar:
    st.header("Settings")
    env_model = default_model()
    models = MODELS if env_model in MODELS else [env_model, *MODELS]
    model = st.selectbox("Model (Groq)", models, index=models.index(env_model))
    max_files = st.slider("Max files to analyze", 1, 25, 8,
                          help="Code files and larger changes are picked first when a PR has more files.")
    github_token = st.text_input(
        "GitHub token (optional)", type="password", placeholder="ghp_…",
        help="Only needed for private repositories or to avoid the anonymous rate limit. "
             "Used for this review only; never sent to the model.",
    )
    st.divider()
    st.caption(
        "This app only reads the PR. To post reviews with inline comments, use the CLI "
        "(`python -m autoreview review <url> --post`) or the GitHub Action."
    )

# ── HEADER ────────────────────────────────
st.title("AutoReview AI")
st.markdown(f"LLM pull request reviewer · structured findings per file · Groq `{model}`")

# ── INPUT ─────────────────────────────────
if "pr_url" not in st.session_state:
    st.session_state.pr_url = ""


def use_example(url: str) -> None:
    st.session_state.pr_url = url


with st.form("review_form", border=False):
    col_url, col_btn = st.columns([5, 1], vertical_alignment="bottom")
    pr_url = col_url.text_input("GitHub PR URL", key="pr_url",
                                placeholder="https://github.com/owner/repo/pull/123")
    submitted = col_btn.form_submit_button("Review PR", type="primary", use_container_width=True)

ex_cols = st.columns(len(EXAMPLES) + 2)
ex_cols[0].caption("Try an example:")
for col, url in zip(ex_cols[1:], EXAMPLES, strict=False):
    ref = parse_pr_url(url)
    col.button(f"{ref.full_name}#{ref.number}", key=f"ex-{url}", on_click=use_example, args=(url,),
               use_container_width=True)

# ── RUN ───────────────────────────────────
if submitted:
    st.session_state.pop("review", None)
    st.session_state.pop("error", None)
    if not pr_url.strip():
        st.session_state.error = ("warning", "Enter a PR URL first.")
    elif not parse_pr_url(pr_url):
        st.session_state.error = ("warning", "That doesn't look like a GitHub PR URL. "
                                             "Expected https://github.com/owner/repo/pull/123")
    else:
        with st.status("Reviewing pull request…", expanded=True) as status:
            bar = st.progress(0.0, text="Fetching PR from GitHub…")

            def progress(name: str, done: int, total: int) -> None:
                bar.progress(done / total, text=f"Analyzed {done}/{total}: {name}")

            try:
                review = run_review(pr_url, github_token=github_token or None, max_files=max_files,
                                    model=model, progress=progress)
            except MissingAPIKeyError:
                status.update(label="Missing API key", state="error")
                st.session_state.error = ("error", "GROQ_API_KEY is not set. Add it to a `.env` file "
                                                   "(see `.env.example`) or the environment and restart.")
            except ReviewError as e:
                status.update(label="Could not fetch the PR", state="error")
                hint = ("" if github_token else
                        " If the repository is private, add a GitHub token in the sidebar.")
                st.session_state.error = ("error", f"{e}.{hint}")
            except Exception as e:  # never let an unexpected error crash the page
                status.update(label="Review failed", state="error")
                st.session_state.error = ("error", f"Unexpected error: {e}")
            else:
                status.update(label=f"Review complete: {review.files_reviewed} file(s) analyzed",
                              state="complete", expanded=False)
                st.session_state.review = review

if "error" in st.session_state:
    level, message = st.session_state.error
    (st.warning if level == "warning" else st.error)(message)


# ── RESULTS ───────────────────────────────
def render_finding(f) -> str:
    color = SEVERITY_COLOR[f.severity]
    loc = f"line {f.line}" if f.line else "no specific line"
    sugg = (f'<div class="ar-sugg"><b>Suggestion:</b> {html.escape(f.suggestion)}</div>'
            if f.suggestion else "")
    return (
        f'<div class="ar-finding" style="border-color:{color}">'
        f'<div class="ar-head">{pill(f.severity, color)} &nbsp;{html.escape(f.category)} · {loc}</div>'
        f"<div>{html.escape(f.message)}</div>{sugg}</div>"
    )


def render_review(review: Review) -> None:
    e = html.escape
    verdict_html = pill(VERDICT_LABEL[review.verdict], VERDICT_COLOR[review.verdict], "ar-verdict")
    name = f"{e(review.owner)}/{e(review.repo)}#{review.pr_number}"
    link = f'<a href="{e(review.pr_url)}" target="_blank">{name}</a>'
    meta = " &nbsp;·&nbsp; ".join([
        link,
        f"<code>{e(review.head_branch)}</code> → <code>{e(review.base_branch)}</code>",
        f'<span class="ar-add">+{review.additions}</span> <span class="ar-del">−{review.deletions}</span>',
        f"{review.total_files} file(s) changed",
        f"model <code>{e(review.model)}</code>",
    ])
    st.markdown(
        f'<div class="ar-card"><h3>{e(review.pr_title)} &nbsp;{verdict_html}</h3>'
        f'<div class="ar-meta">{meta}</div></div>',
        unsafe_allow_html=True,
    )

    counts = review.severity_counts
    cols = st.columns(5)
    for col, sev in zip(cols, ("critical", "high", "medium", "low"), strict=False):
        col.metric(sev.capitalize(), counts[sev])
    cols[4].metric("Files reviewed", f"{review.files_reviewed}/{review.total_files}")

    with st.container(border=True):
        st.markdown("**Summary**")
        st.markdown(review.summary or "_No summary._")

    tab_files, tab_table, tab_skipped = st.tabs(
        ["Findings by file", "All findings", f"Not reviewed ({len(review.skipped_files)})"]
    )

    with tab_files:
        if not review.files:
            st.info("No files with a textual diff to review.")
        for fr in review.files:
            per = {s: sum(1 for f in fr.findings if f.severity == s) for s in SEVERITY_COLOR}
            badges = " ".join(f":{SEVERITY_ST[s]}[{n} {s}]" for s, n in per.items() if n)
            badges = badges or ":green[no findings]"
            if fr.parse_mode == "error":
                badges = ":red[analysis failed]"
            label = f"`{fr.file}` · +{fr.additions}/−{fr.deletions} · {badges}"
            with st.expander(label, expanded=per["critical"] + per["high"] > 0):
                if fr.error:
                    st.error(fr.error)
                if fr.summary:
                    st.caption(fr.summary)
                if fr.parse_mode == "text":
                    st.caption("The model ignored the JSON format; "
                               "findings were parsed from its text answer.")
                if fr.findings:
                    st.markdown("".join(render_finding(f) for f in fr.findings), unsafe_allow_html=True)
                elif fr.parse_mode == "text" and fr.raw:
                    st.text(fr.raw)
                elif not fr.error:
                    st.success("No issues found in this file.")

    with tab_table:
        findings = sort_findings(review.findings)
        if findings:
            st.dataframe(
                [{"severity": f.severity, "category": f.category, "file": f.file, "line": f.line,
                  "finding": f.message, "suggestion": f.suggestion} for f in findings],
                use_container_width=True, hide_index=True,
            )
        else:
            st.success("No findings.")

    with tab_skipped:
        if review.skipped_files:
            st.markdown("\n".join(f"- {s}" for s in review.skipped_files))
        else:
            st.caption("Every changed file with a diff was reviewed.")

    slug = f"{review.repo}-pr{review.pr_number}"
    d1, d2, _ = st.columns([1, 1, 3])
    d1.download_button("Download Markdown", to_markdown(review), file_name=f"autoreview-{slug}.md",
                       mime="text/markdown", use_container_width=True)
    d2.download_button("Download JSON", to_json(review), file_name=f"autoreview-{slug}.json",
                       mime="application/json", use_container_width=True)


if "review" in st.session_state:
    render_review(st.session_state.review)
elif "error" not in st.session_state:
    st.info("Paste a GitHub pull request URL and press **Review PR**. Each changed file is analyzed "
            "separately into findings with a severity, category and line; the verdict follows from them "
            "(any critical or high finding means *Request changes*).")

# ── FOOTER ────────────────────────────────
st.divider()
st.caption("Built with LangChain + Groq + PyGithub + Streamlit · "
           "[Source](https://github.com/krish-patel-ai/Autoreview-AI)")
