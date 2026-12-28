"""Unified diff helpers.

GitHub only accepts an inline review comment on a line that appears in the pull
request diff: an added line or an unchanged context line inside a hunk, on the
RIGHT (new file) side. These helpers work out which new-file line numbers are
commentable, so findings outside the diff can go into the review body instead
of failing the whole review.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


@dataclass
class PatchLines:
    """Line numbers touched by a patch."""

    added: set[int] = field(default_factory=set)      # new-file numbers of '+' lines
    context: set[int] = field(default_factory=set)    # new-file numbers of ' ' lines
    deleted: set[int] = field(default_factory=set)    # old-file numbers of '-' lines
    # (old_start, old_len, new_start, new_len) per hunk
    hunks: list[tuple[int, int, int, int]] = field(default_factory=list)

    @property
    def commentable(self) -> set[int]:
        return self.added | self.context


def _iter_hunk_lines(patch: str):
    """Yield (kind, old_no, new_no, text) for every line inside a hunk.

    kind is '+', '-', ' ' or '@' (hunk header). Lines outside hunks (file headers
    such as 'diff --git', '--- a/x', '+++ b/x') are skipped. Hunk line counts are
    used to know where a hunk ends, so a '--- a/next_file' header after a hunk is
    not mistaken for a deleted line.
    """
    old_no = new_no = 0
    old_left = new_left = 0
    for raw in (patch or "").splitlines():
        header = HUNK_RE.match(raw)
        if header:
            old_start, old_len, new_start, new_len = header.groups()
            old_no, new_no = int(old_start), int(new_start)
            old_left = 1 if old_len is None else int(old_len)
            new_left = 1 if new_len is None else int(new_len)
            yield "@", (old_no, old_left, new_no, new_left), None, raw
            continue
        if old_left <= 0 and new_left <= 0:
            continue  # outside a hunk
        if raw.startswith("\\"):
            continue  # "\ No newline at end of file"
        marker = raw[:1]
        if marker == "+":
            yield "+", None, new_no, raw[1:]
            new_no += 1
            new_left -= 1
        elif marker == "-":
            yield "-", old_no, None, raw[1:]
            old_no += 1
            old_left -= 1
        else:
            # ' ' context line; an empty string is a context line whose leading space was stripped
            yield " ", old_no, new_no, raw[1:]
            old_no += 1
            new_no += 1
            old_left -= 1
            new_left -= 1


def parse_patch(patch: str) -> PatchLines:
    """Parse a unified diff patch (one file, as GitHub returns it) into line sets."""
    result = PatchLines()
    for kind, old_no, new_no, _ in _iter_hunk_lines(patch):
        if kind == "@":
            result.hunks.append(old_no)
        elif kind == "+":
            result.added.add(new_no)
        elif kind == "-":
            result.deleted.add(old_no)
        else:
            result.context.add(new_no)
    return result


def commentable_lines(patch: str) -> set[int]:
    """New-file line numbers GitHub accepts for an inline comment (added + context lines)."""
    return parse_patch(patch).commentable


def map_line(line: int | None, valid: set[int], snap: int = 0) -> int | None:
    """Return a commentable line for `line`, or None if it is outside the diff.

    With snap > 0, a line within `snap` lines of a commentable line is moved to the
    nearest one (ties go to the earlier line). The default is exact matching only.
    """
    if line is None or not valid:
        return None
    if line in valid:
        return line
    for distance in range(1, snap + 1):
        for candidate in (line - distance, line + distance):
            if candidate in valid:
                return candidate
    return None


def annotate_patch(patch: str) -> str:
    """Render a patch with new-file line numbers in a left column.

    The model is asked to report these numbers, so the lines it gives can be
    checked against the diff instead of being guessed from hunk headers.

        @@ -10,3 +10,4 @@ def f():
          10    x = 1
          11  + y = 2
              - z = 3
    """
    out: list[str] = []
    for kind, _old, new_no, text in _iter_hunk_lines(patch):
        if kind == "@":
            out.append(text)
        elif kind == "-":
            out.append(f"{'':>5} - {text}")
        else:
            out.append(f"{new_no:>5} {'+' if kind == '+' else ' '} {text}")
    return "\n".join(out)


def truncate_patch(patch: str, max_chars: int) -> tuple[str, bool]:
    """Cut a patch to at most max_chars, at a line boundary. Returns (patch, truncated)."""
    if patch is None:
        return "", False
    if len(patch) <= max_chars:
        return patch, False
    cut = patch.rfind("\n", 0, max_chars)
    if cut <= 0:
        cut = max_chars
    return patch[:cut], True
