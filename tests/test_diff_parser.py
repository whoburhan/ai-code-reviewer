"""Tests for unified diff parsing.

We use real-looking diff snippets to make sure the parser handles
the various edge cases GitHub throws at us: renames, new files,
deletions, multi-hunk diffs, and context lines.
"""

import pytest

from src.parsers.diff_parser import parse_diff, should_skip_file


SIMPLE_DIFF = """diff --git a/src/utils.py b/src/utils.py
--- a/src/utils.py
+++ b/src/utils.py
@@ -10,6 +10,8 @@ def parse_config(path):
     config = yaml.safe_load(f)
     return config

+def validate_config(config):
+    if "name" not in config:
+        raise ValueError("Missing 'name' in config")
+
 def format_output(data):
     return json.dumps(data, indent=2)
"""

NEW_FILE_DIFF = """diff --git a/tests/test_new.py b/tests/test_new.py
--- /dev/null
+++ b/tests/test_new.py
@@ -0,0 +1,5 @@
+import pytest
+
+def test_basic():
+    assert 1 + 1 == 2
+    assert True
"""

MULTI_HUNK_DIFF = """diff --git a/app.py b/app.py
--- a/app.py
+++ b/app.py
@@ -5,3 +5,4 @@ import os
 from flask import Flask
+from flask import jsonify

@@ -20,4 +21,6 @@ def index():
     return "hello"
+
+def health():
+    return jsonify(status="ok")
"""


class TestParseDiff:

    def test_simple_addition(self):
        files = parse_diff(SIMPLE_DIFF)
        assert len(files) == 1
        assert files[0].path == "src/utils.py"
        assert len(files[0].hunks) == 1
        assert files[0].total_additions == 4

    def test_new_file_detected(self):
        files = parse_diff(NEW_FILE_DIFF)
        assert len(files) == 1
        assert files[0].is_new is True
        assert files[0].path == "tests/test_new.py"

    def test_multi_hunk(self):
        files = parse_diff(MULTI_HUNK_DIFF)
        assert len(files) == 1
        assert len(files[0].hunks) == 2

    def test_language_detection(self):
        files = parse_diff(SIMPLE_DIFF)
        assert files[0].language == "python"

    def test_empty_diff_returns_nothing(self):
        files = parse_diff("")
        assert files == []

    def test_hunk_text_output(self):
        files = parse_diff(SIMPLE_DIFF)
        text = files[0].hunks[0].to_text()
        assert "+ def validate_config(config):" in text
        assert "  config = yaml.safe_load(f)" in text


class TestShouldSkipFile:

    def test_skips_lock_files(self):
        assert should_skip_file("package-lock.json", ["package-lock.json"])

    def test_skips_by_glob(self):
        assert should_skip_file("bundle.min.js", ["*.min.js"])

    def test_allows_normal_files(self):
        assert not should_skip_file("src/app.py", ["*.lock", "*.min.js"])

    def test_skips_vendor_directory(self):
        assert should_skip_file("vendor/lib/thing.go", ["vendor/*"])
