"""AutoReview AI: LLM pull request reviewer.

The package holds the pieces that do not need a UI: GitHub fetching, diff parsing,
structured per-file analysis, verdict logic, review posting, the CLI used by the
GitHub Action, and the FastAPI service.
"""

__version__ = "0.2.0"

DEFAULT_MODEL = "openai/gpt-oss-120b"
