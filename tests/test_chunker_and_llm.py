"""Tests for code chunking and LLM response parsing."""

import pytest

from src.rag.chunker import chunk_by_semantics, CodeChunk
from src.llm.reviewer import _extract_json, ReviewComment


class TestChunker:

    PYTHON_FILE = '''"""Module docstring."""

import os
import sys


def helper_function(x):
    """A small helper."""
    return x * 2


class DataProcessor:
    """Processes data."""

    def __init__(self, config):
        self.config = config

    def run(self, data):
        return [self.transform(item) for item in data]

    def transform(self, item):
        return item.strip().lower()


def main():
    processor = DataProcessor({})
    processor.run(["Hello", "World"])
'''

    def test_splits_python_on_functions(self):
        chunks = chunk_by_semantics(self.PYTHON_FILE, "processor.py")
        # Should get: imports, helper_function, DataProcessor class, main
        assert len(chunks) >= 3

    def test_preserves_file_path(self):
        chunks = chunk_by_semantics(self.PYTHON_FILE, "src/processor.py")
        assert all(c.file_path == "src/processor.py" for c in chunks)

    def test_import_block_is_separate(self):
        chunks = chunk_by_semantics(self.PYTHON_FILE, "mod.py")
        import_chunk = [c for c in chunks if c.chunk_type == "imports"]
        assert len(import_chunk) == 1
        assert "import os" in import_chunk[0].content

    def test_embedding_text_includes_path(self):
        chunk = CodeChunk(
            content="def foo(): pass",
            file_path="bar.py",
            start_line=1,
            end_line=1,
            chunk_type="function",
        )
        assert "# File: bar.py" in chunk.to_embedding_text()

    def test_empty_file(self):
        chunks = chunk_by_semantics("", "empty.py")
        assert chunks == []

    def test_unknown_language_falls_back(self):
        content = "line1\nline2\nline3\n" * 50
        chunks = chunk_by_semantics(content, "data.txt")
        assert len(chunks) >= 1

    def test_token_estimate(self):
        chunk = CodeChunk(
            content="x" * 400,
            file_path="f.py",
            start_line=1,
            end_line=10,
            chunk_type="module",
        )
        assert chunk.token_estimate == 100  # 400 chars / 4


class TestExtractJSON:

    def test_clean_json(self):
        result = _extract_json('{"comments": [], "summary": "ok"}')
        assert result == {"comments": [], "summary": "ok"}

    def test_markdown_wrapped(self):
        text = '```json\n{"comments": [], "summary": "ok"}\n```'
        result = _extract_json(text)
        assert result is not None
        assert result["summary"] == "ok"

    def test_json_with_preamble(self):
        text = 'Here is my review:\n{"comments": [], "summary": "fine"}'
        result = _extract_json(text)
        assert result is not None

    def test_invalid_json_returns_none(self):
        result = _extract_json("this is not json at all")
        assert result is None

    def test_partial_json_returns_none(self):
        result = _extract_json('{"comments": [')
        assert result is None
