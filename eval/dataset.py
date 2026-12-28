"""Loading eval cases.

Each case is a pair of files in eval/cases/:
  NN_name.diff  one file's unified diff, in the form GitHub returns as `patch` (starts at @@)
  NN_name.json  metadata: id, filename, language, status, title, clean, bugs[]

A bug label has the new-file `line` of the planted bug, its `category` and `severity`,
a human `label`, and `keywords` used for matching a finding's message.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from autoreview.diff_utils import parse_patch

CASES_DIR = Path(__file__).resolve().parent / "cases"


@dataclass
class LabeledBug:
    line: int
    category: str
    severity: str
    label: str
    keywords: list[str] = field(default_factory=list)


@dataclass
class Case:
    id: str
    filename: str
    patch: str
    title: str = ""
    language: str = ""
    status: str = "modified"
    bugs: list[LabeledBug] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return not self.bugs

    def as_file(self) -> dict:
        """The file dict the analyzer expects (same shape as github_client.fetch_pr_data files)."""
        lines = parse_patch(self.patch)
        return {
            "filename": self.filename,
            "status": self.status,
            "additions": len(lines.added),
            "deletions": len(lines.deleted),
            "patch": self.patch,
            "full_patch": self.patch,
            "truncated": False,
        }


def load_cases(directory: Path | str = CASES_DIR, only: list[str] | None = None) -> list[Case]:
    directory = Path(directory)
    cases = []
    for meta_path in sorted(directory.glob("*.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if only and meta["id"] not in only and meta_path.stem not in only:
            continue
        patch = meta_path.with_suffix(".diff").read_text(encoding="utf-8")
        cases.append(Case(
            id=meta["id"],
            filename=meta["filename"],
            patch=patch,
            title=meta.get("title", ""),
            language=meta.get("language", ""),
            status=meta.get("status", "modified"),
            bugs=[LabeledBug(**b) for b in meta.get("bugs", [])],
        ))
    return cases
