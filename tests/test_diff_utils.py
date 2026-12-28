from autoreview.diff_utils import (
    annotate_patch,
    commentable_lines,
    map_line,
    parse_patch,
    truncate_patch,
)

MULTI_HUNK = """@@ -3,7 +3,8 @@ import json
 import os
 import re
-from typing import List
+from typing import Any
+

 def load(path):
-    with open(path) as fh:
+    with open(path, encoding="utf-8") as fh:
         return json.load(fh)
@@ -40,6 +41,4 @@ class Store:
     def get(self, key):
-        if key in self.data:
-            return self.data[key]
-        return None
+        return self.data.get(key)

     def put(self, key, value):
"""


def test_multi_hunk_added_context_and_deleted_lines():
    lines = parse_patch(MULTI_HUNK)
    # hunk 1: new lines 3..10 ; hunk 2: new lines 41..44
    assert lines.added == {5, 6, 9, 42}
    assert lines.context == {3, 4, 7, 8, 10, 41, 43, 44}
    assert lines.deleted == {5, 8, 41, 42, 43}
    assert lines.hunks == [(3, 7, 3, 8), (40, 6, 41, 4)]
    assert commentable_lines(MULTI_HUNK) == lines.added | lines.context


def test_hunk_line_counts_match_header():
    lines = parse_patch(MULTI_HUNK)
    new_in_hunk1 = {n for n in lines.commentable if n < 20}
    new_in_hunk2 = {n for n in lines.commentable if n > 20}
    assert len(new_in_hunk1) == 8 and len(new_in_hunk2) == 4


def test_no_newline_marker_is_ignored():
    patch = (
        "@@ -1,2 +1,2 @@\n"
        " first\n"
        "-second\n"
        "\\ No newline at end of file\n"
        "+second changed\n"
        "\\ No newline at end of file\n"
    )
    lines = parse_patch(patch)
    assert lines.added == {2}
    assert lines.context == {1}
    assert lines.deleted == {2}


def test_new_file_patch():
    patch = "@@ -0,0 +1,3 @@\n+a = 1\n+b = 2\n+c = a + b\n"
    assert commentable_lines(patch) == {1, 2, 3}


def test_deleted_file_has_no_commentable_lines():
    patch = "@@ -1,3 +0,0 @@\n-a = 1\n-b = 2\n-c = 3\n"
    lines = parse_patch(patch)
    assert lines.commentable == set()
    assert lines.deleted == {1, 2, 3}


def test_hunk_header_without_counts_means_one_line():
    patch = "@@ -7 +7 @@\n-old\n+new\n"
    assert parse_patch(patch).added == {7}


def test_file_headers_and_next_file_are_not_counted():
    patch = (
        "diff --git a/x.py b/x.py\n"
        "--- a/x.py\n"
        "+++ b/x.py\n"
        "@@ -1,2 +1,2 @@\n"
        " keep\n"
        "-gone\n"
        "+here\n"
        "diff --git a/y.py b/y.py\n"
        "--- a/y.py\n"
        "+++ b/y.py\n"
    )
    lines = parse_patch(patch)
    assert lines.added == {2}
    assert lines.context == {1}
    assert lines.deleted == {2}


def test_added_line_that_looks_like_a_header_inside_a_hunk():
    patch = "@@ -1,1 +1,3 @@\n x\n+++counter\n+--flag\n"
    lines = parse_patch(patch)
    assert lines.added == {2, 3}


def test_blank_context_line_without_leading_space():
    patch = "@@ -1,3 +1,4 @@\n a\n\n+b\n c\n"
    lines = parse_patch(patch)
    assert lines.context == {1, 2, 4}
    assert lines.added == {3}


def test_empty_patch():
    assert commentable_lines("") == set()
    assert commentable_lines(None) == set()


def test_map_line_exact_and_outside():
    valid = commentable_lines(MULTI_HUNK)
    assert map_line(9, valid) == 9
    assert map_line(25, valid) is None       # between hunks
    assert map_line(None, valid) is None
    assert map_line(5, set()) is None


def test_map_line_snap():
    valid = {10, 11, 20}
    assert map_line(12, valid, snap=0) is None
    assert map_line(12, valid, snap=1) == 11
    assert map_line(15, valid, snap=2) is None
    assert map_line(19, valid, snap=3) == 20


def test_annotate_patch_shows_new_line_numbers():
    text = annotate_patch(MULTI_HUNK)
    rows = text.splitlines()
    assert rows[0].startswith("@@ -3,7 +3,8 @@")
    assert "    5 + from typing import Any" in rows
    assert "      - from typing import List" in rows
    assert "   42 +         return self.data.get(key)" in rows


def test_truncate_patch_cuts_at_line_boundary():
    patch = "line one\nline two\nline three\n"
    out, truncated = truncate_patch(patch, 12)
    assert truncated is True
    assert out == "line one"
    assert truncate_patch(patch, 1000) == (patch, False)
    assert truncate_patch(None, 10) == ("", False)
