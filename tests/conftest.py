import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Tests must never reach a real LLM or GitHub.
for var in ("GROQ_API_KEY", "GITHUB_TOKEN", "GH_TOKEN", "GITHUB_ACTIONS", "GITHUB_EVENT_PATH",
            "GITHUB_STEP_SUMMARY", "GITHUB_OUTPUT", "GITHUB_API_URL", "GITHUB_SERVER_URL",
            "AUTOREVIEW_MODEL", "AUTOREVIEW_API_KEY"):
    os.environ.pop(var, None)


class FakeLLM:
    """Chat model stand-in. Returns queued responses in order (the last one repeats).

    A response may be a string, an Exception (raised), or a callable(messages) -> str.
    """

    def __init__(self, *responses):
        self.responses = list(responses) or ['{"verdict": "APPROVE", "summary": "ok", "findings": []}']
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        resp = self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]
        if isinstance(resp, Exception):
            raise resp
        if callable(resp):
            resp = resp(messages)
        return SimpleNamespace(content=resp)


class RoutingLLM:
    """Answers per prompt type: file analysis prompts get `analysis(messages)`, summary prompts `summary`."""

    def __init__(self, analysis, summary="LLM summary."):
        self.analysis = analysis
        self.summary = summary
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        system = messages[0].content
        if "top-level comment" in system:
            return SimpleNamespace(content=self.summary)
        return SimpleNamespace(content=self.analysis(messages) if callable(self.analysis) else self.analysis)


def findings_json(*findings, verdict="COMMENT", summary="file summary"):
    return json.dumps({"verdict": verdict, "summary": summary, "findings": list(findings)})


SAMPLE_PATCH = """@@ -1,6 +1,8 @@
 import os
-import sys
+import sqlite3
+
 def get_user(conn, name):
-    return None
+    query = "SELECT * FROM users WHERE name = '" + name + "'"
+    return conn.execute(query).fetchone()


@@ -20,3 +22,4 @@ def helper():
     x = 1
+    y = 2
     return x
"""


@pytest.fixture
def fake_llm():
    return FakeLLM


@pytest.fixture
def pr_data():
    """What fetch_pr_data returns for a small PR."""
    return {
        "success": True,
        "pr_url": "https://github.com/octo/demo/pull/7",
        "pr_title": "Add user lookup",
        "pr_description": "Adds get_user.",
        "pr_number": 7,
        "owner": "octo",
        "repo": "demo",
        "base_branch": "main",
        "head_branch": "feature/users",
        "head_sha": "abc1234def5678",
        "total_files": 2,
        "additions": 6,
        "deletions": 2,
        "files": [
            {"filename": "app/db.py", "status": "modified", "additions": 5, "deletions": 2,
             "patch": SAMPLE_PATCH, "full_patch": SAMPLE_PATCH, "truncated": False},
            {"filename": "README.md", "status": "modified", "additions": 1, "deletions": 0,
             "patch": "@@ -1,1 +1,2 @@\n # Demo\n+More docs.", "full_patch": "@@ -1,1 +1,2 @@\n # Demo\n+More docs.",
             "truncated": False},
        ],
        "skipped_files": [],
    }
