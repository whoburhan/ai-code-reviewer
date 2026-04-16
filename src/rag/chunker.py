"""Split source code files into chunks suitable for embedding.

Code has different structure than prose. We chunk on semantic
boundaries (functions, classes, imports) rather than fixed token
counts. This means a retrieved chunk is usually a complete function
or class, which gives the LLM much better context than a random
slice of 800 tokens.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from loguru import logger


@dataclass
class CodeChunk:
    """A chunk of source code with metadata for retrieval."""
    content: str
    file_path: str
    start_line: int
    end_line: int
    chunk_type: str  # "function", "class", "imports", "module"

    @property
    def token_estimate(self) -> int:
        """Rough token count. 1 token ≈ 4 chars for code."""
        return len(self.content) // 4

    def to_embedding_text(self) -> str:
        """Format for the embedding model. Includes file path as context."""
        return f"# File: {self.file_path}\n{self.content}"


# Patterns that indicate a new semantic block in common languages
BLOCK_PATTERNS = {
    "python": re.compile(r"^(class |def |async def )", re.MULTILINE),
    "javascript": re.compile(
        r"^(function |const \w+ = |class |export )", re.MULTILINE
    ),
    "typescript": re.compile(
        r"^(function |const \w+ = |class |export |interface |type )",
        re.MULTILINE,
    ),
    "go": re.compile(r"^(func |type )", re.MULTILINE),
    "rust": re.compile(r"^(fn |pub fn |impl |struct |enum |trait )", re.MULTILINE),
    "java": re.compile(
        r"^(\s*(public|private|protected)?\s*(static)?\s*(class|interface|void|int|String|boolean))",
        re.MULTILINE,
    ),
}

# Extensions we know how to chunk. Other files get simple line-based splitting.
SUPPORTED_EXTENSIONS = {
    ".py": "python", ".js": "javascript", ".ts": "typescript",
    ".tsx": "typescript", ".jsx": "javascript", ".go": "go",
    ".rs": "rust", ".java": "java",
}


def _detect_language(file_path: str) -> str | None:
    suffix = Path(file_path).suffix.lower()
    return SUPPORTED_EXTENSIONS.get(suffix)


def chunk_by_semantics(
    content: str, file_path: str, max_chunk_tokens: int = 800
) -> list[CodeChunk]:
    """Split a source file on function/class boundaries.

    If we can detect the language, we split on semantic boundaries.
    Otherwise, we fall back to splitting every N lines. Either way,
    chunks that exceed max_chunk_tokens get split further.
    """
    language = _detect_language(file_path)
    lines = content.split("\n")

    if not lines:
        return []

    # Try semantic splitting for known languages
    if language and language in BLOCK_PATTERNS:
        return _semantic_split(content, lines, file_path, language, max_chunk_tokens)

    # Fallback: fixed-size line chunks
    return _line_split(lines, file_path, max_chunk_tokens)


def _semantic_split(
    content: str,
    lines: list[str],
    file_path: str,
    language: str,
    max_tokens: int,
) -> list[CodeChunk]:
    """Split on function/class boundaries for a known language."""
    pattern = BLOCK_PATTERNS[language]
    chunks: list[CodeChunk] = []

    # Find line numbers where blocks start
    block_starts = []
    for i, line in enumerate(lines):
        if pattern.match(line):
            block_starts.append(i)

    if not block_starts:
        return _line_split(lines, file_path, max_tokens)

    # If there's content before the first block (imports, module docstring),
    # capture it as its own chunk
    if block_starts[0] > 0:
        preamble = "\n".join(lines[: block_starts[0]])
        if preamble.strip():
            chunks.append(CodeChunk(
                content=preamble,
                file_path=file_path,
                start_line=1,
                end_line=block_starts[0],
                chunk_type="imports",
            ))

    # Each block runs from its start to the line before the next block
    for i, start in enumerate(block_starts):
        end = block_starts[i + 1] if i + 1 < len(block_starts) else len(lines)
        block_content = "\n".join(lines[start:end])

        chunk = CodeChunk(
            content=block_content,
            file_path=file_path,
            start_line=start + 1,
            end_line=end,
            chunk_type="function" if "def " in lines[start] or "func " in lines[start] else "class",
        )

        # If this block is too large, subdivide it
        if chunk.token_estimate > max_tokens:
            sub_chunks = _line_split(
                lines[start:end], file_path, max_tokens, offset=start
            )
            chunks.extend(sub_chunks)
        else:
            chunks.append(chunk)

    return chunks


def _line_split(
    lines: list[str],
    file_path: str,
    max_tokens: int,
    offset: int = 0,
) -> list[CodeChunk]:
    """Fallback: split into fixed-size line groups."""
    # Approximate lines per chunk from token budget
    avg_chars_per_line = max(
        sum(len(l) for l in lines) / max(len(lines), 1), 40
    )
    lines_per_chunk = max(int(max_tokens * 4 / avg_chars_per_line), 10)

    chunks = []
    for i in range(0, len(lines), lines_per_chunk):
        block = lines[i : i + lines_per_chunk]
        content = "\n".join(block)
        if content.strip():
            chunks.append(CodeChunk(
                content=content,
                file_path=file_path,
                start_line=offset + i + 1,
                end_line=offset + i + len(block),
                chunk_type="module",
            ))

    return chunks


def index_directory(
    repo_path: str | Path,
    max_chunk_tokens: int = 800,
    ignore_dirs: set[str] | None = None,
) -> list[CodeChunk]:
    """Walk a repo directory and chunk all source files.

    Skips hidden directories, common dependency folders, and binary files.
    Returns a flat list of chunks ready for embedding.
    """
    if ignore_dirs is None:
        ignore_dirs = {
            ".git", "node_modules", ".venv", "venv", "__pycache__",
            ".tox", ".eggs", "dist", "build", ".mypy_cache",
        }

    repo_path = Path(repo_path)
    all_chunks: list[CodeChunk] = []
    file_count = 0

    for file_path in repo_path.rglob("*"):
        if not file_path.is_file():
            continue

        # Skip hidden and ignored directories
        parts = file_path.relative_to(repo_path).parts
        if any(p.startswith(".") or p in ignore_dirs for p in parts[:-1]):
            continue

        # Only index text source files
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        try:
            content = file_path.read_text(encoding="utf-8", errors="ignore")
        except (OSError, UnicodeDecodeError):
            continue

        relative = str(file_path.relative_to(repo_path))
        chunks = chunk_by_semantics(content, relative, max_chunk_tokens)
        all_chunks.extend(chunks)
        file_count += 1

    logger.info(f"Indexed {file_count} files into {len(all_chunks)} chunks")
    return all_chunks
