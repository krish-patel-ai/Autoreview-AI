# main.py — AutoReview AI
# LangChain-based autonomous GitHub PR reviewer.
#
# Two entry points:
#   review_pr()         agent mode: a tool-calling agent fetches, analyzes and posts the review
#   review_pr_simple()  report mode: the structured pipeline in the `autoreview` package, no posting
#
# Nothing is built at import time (no LLM, no agent), so this module imports without keys.

from __future__ import annotations

from functools import lru_cache

from dotenv import load_dotenv

from autoreview.github_client import fetch_pr_data, format_pr_data
from autoreview.llm import default_model, get_llm
from autoreview.review import DEFAULT_MAX_FILES, review_from_data
from tools import AGENT_TOOLS, end_session, reset_request_token, set_request_token, start_session

load_dotenv()

SYSTEM_PROMPT = """You are AutoReview AI — an expert autonomous GitHub PR reviewer.

Your job when given a PR URL:
1. Use fetch_pr_diff to get the PR details and code changes
2. Use analyze_diff for each changed file to find bugs, security issues, style problems
3. Use post_inline_comment for specific problems, using the new-file line numbers shown in the diff
4. Use post_overall_review to post the final verdict; it submits the inline comments with it as one review

Be thorough but concise. Focus on real issues that matter.
Always complete all 4 steps — don't stop after fetching.

If GitHub token is not available, still analyze and return the review as text.
"""


# ── AGENT (built lazily) ──────────────────
def build_agent_executor(llm=None, verbose: bool = True):
    from langchain.agents import AgentExecutor, create_tool_calling_agent
    from langchain_core.prompts import ChatPromptTemplate

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}"),
    ])
    llm = llm or get_llm()
    agent = create_tool_calling_agent(llm, AGENT_TOOLS, prompt)
    return AgentExecutor(
        agent=agent,
        tools=AGENT_TOOLS,
        verbose=verbose,
        max_iterations=15,
        handle_parsing_errors=True,
    )


@lru_cache(maxsize=1)
def get_agent_executor():
    return build_agent_executor()


# ─────────────────────────────────────────
# AGENT REVIEW (can post to GitHub)
# ─────────────────────────────────────────
def review_pr(pr_url: str, github_token: str | None = None, executor=None) -> dict:
    """
    Review a GitHub PR with the tool-calling agent.
    Returns {"success", "pr_url", "review", "error"}.
    """
    print(f"\n{'=' * 60}")
    print("AutoReview AI starting review...")
    print(f"PR: {pr_url}")
    print("=" * 60)

    token_handle = set_request_token(github_token)
    session_handle = start_session()
    try:
        executor = executor or get_agent_executor()
        result = executor.invoke({
            "input": f"""
Please review this GitHub Pull Request: {pr_url}
GitHub token available for posting: {'yes' if github_token else 'no'}

Steps to follow:
1. Fetch the PR diff using fetch_pr_diff
2. Analyze each changed file using analyze_diff
3. Add inline comments for specific issues using post_inline_comment
4. Post the overall verdict using post_overall_review

Provide a thorough code review focusing on:
- Bugs and logic errors
- Security vulnerabilities
- Code style and best practices
- Performance issues
"""
        })
        output = result.get("output", "")
        print("\nReview complete!")
        print(f"\nOutput:\n{output}")
        return {"success": True, "pr_url": pr_url, "review": output, "error": None}

    except Exception as e:
        print(f"\nError: {e}")
        return {"success": False, "pr_url": pr_url, "review": None, "error": str(e)}
    finally:
        end_session(session_handle)
        reset_request_token(token_handle)


# ─────────────────────────────────────────
# SIMPLE REVIEW (no posting; used by `python main.py`)
# ─────────────────────────────────────────
def _file_text(fr) -> str:
    if fr.error:
        return f"ERROR analyzing this file: {fr.error}"
    lines = [f"VERDICT: {fr.verdict}"]
    if fr.summary:
        lines.append(f"SUMMARY: {fr.summary}")
    for f in fr.findings:
        loc = f"line {f.line}" if f.line else "no line"
        lines.append(f"- [{f.severity}/{f.category}] {loc}: {f.message}")
        if f.suggestion:
            lines.append(f"  Suggestion: {f.suggestion}")
    if not fr.findings and fr.parse_mode == "text" and fr.raw:
        lines.append(fr.raw)
    return "\n".join(lines)


def review_pr_simple(
    pr_url: str,
    github_token: str | None = None,
    max_files: int = DEFAULT_MAX_FILES,
    llm=None,
    model: str | None = None,
) -> dict:
    """
    Reviews a PR without posting comments to GitHub.
    Each changed file is analyzed separately into structured findings, the verdict is
    derived from the findings, and the model writes a short summary. Never raises:
    errors come back as {"success": False, "error": ...}.

    Returned keys: success, pr_url, pr_data, analysis, verdict, review (autoreview.models.Review), error.
    """
    print("\nFetching PR data...")
    try:
        model_name = model or default_model()
        llm = llm or get_llm(model_name)
        data = fetch_pr_data(pr_url=pr_url, github_token=github_token)
        if not data["success"]:
            return {"success": False, "error": data["error"], "review": None}
        print(f"PR fetched: {len(data['files'])} file(s) with diffs")

        review = review_from_data(data, llm, max_files=max_files, model=model_name)
        analysis = "\n\n".join(f"## {fr.file}\n{_file_text(fr)}" for fr in review.files)
        print("Analysis complete!")

        return {
            "success":  True,
            "pr_url":   pr_url,
            "pr_data":  format_pr_data(data),
            "analysis": analysis or "No file changes with diffs to analyze.",
            "verdict":  f"VERDICT: {review.verdict}\n\n{review.summary}",
            "review":   review,
            "error":    None,
        }
    except Exception as e:
        # Catch-all so an unexpected error (network, missing key, anything)
        # never crashes the caller — it always gets a usable dict back
        return {"success": False, "error": f"Unexpected error: {e}", "review": None}


# ─────────────────────────────────────────
# RUN
# ─────────────────────────────────────────
if __name__ == "__main__":
    # Test with a real public PR
    test_pr = "https://github.com/langchain-ai/langchain/pull/1"

    print("Mode: Simple review (no GitHub token needed for demo)")
    result = review_pr_simple(test_pr, None)

    if result["success"]:
        print(f"\n{'=' * 60}")
        print("PR DATA SUMMARY:")
        print(result["pr_data"][:500])
        print("\nANALYSIS:")
        print(result["analysis"])
        print("\nFINAL VERDICT:")
        print(result["verdict"])
    else:
        print(f"Failed: {result['error']}")
