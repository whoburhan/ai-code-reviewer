"""Parse unified diffs into structured review units.

GitHub's PR diff format follows the unified diff spec: each file has a
header, then one or more "hunks" showing changed lines with surrounding
context. We parse these into structured objects that the LLM can reason
about without needing to understand diff syntax.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger


@dataclass
class DiffLine:
    """A single line from a diff hunk."""
    number: int | None  # Line number in the new file (None for deletions)
    content: str
    kind: str  # "add", "remove", or "context"


@dataclass
class DiffHunk:
    """A contiguous block of changes within a file."""
    start_line: int
    end_line: int
    lines: list[DiffLine] = field(default_factory=list)

    @property
    def additions(self) -> list[DiffLine]:
        return [l for l in self.lines if l.kind == "add"]

    @property
    def deletions(self) -> list[DiffLine]:
        return [l for l in self.lines if l.kind == "remove"]

    def to_text(self) -> str:
        """Reconstruct the hunk as readable code for the LLM."""
        parts = []
        for line in self.lines:
            prefix = {"add": "+ ", "remove": "- ", "context": "  "}[line.kind]
            parts.append(f"{prefix}{line.content}")
        return "\n".join(parts)


@dataclass
class FileDiff:
    """All changes to a single file in the PR."""
    path: str
    hunks: list[DiffHunk] = field(default_factory=list)
    is_new: bool = False
    is_deleted: bool = False
    is_renamed: bool = False
    old_path: str | None = None

    @property
    def language(self) -> str:
        """Guess the language from the file extension."""
        ext_map = {
            ".py": "python", ".js": "javascript", ".ts": "typescript",
            ".jsx": "jsx", ".tsx": "tsx", ".go": "go", ".rs": "rust",
            ".java": "java", ".rb": "ruby", ".cpp": "cpp", ".c": "c",
            ".cs": "csharp", ".swift": "swift", ".kt": "kotlin",
            ".php": "php", ".sql": "sql", ".sh": "bash",
            ".yaml": "yaml", ".yml": "yaml", ".json": "json",
            ".md": "markdown", ".html": "html", ".css": "css",
        }
        suffix = Path(self.path).suffix.lower()
        return ext_map.get(suffix, "text")

    @property
    def total_additions(self) -> int:
        return sum(len(h.additions) for h in self.hunks)

    @property
    def total_deletions(self) -> int:
        return sum(len(h.deletions) for h in self.hunks)


# Regex for the @@ hunk header: @@ -old_start,old_count +new_start,new_count @@
HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")


def parse_diff(diff_text: str) -> list[FileDiff]:
    """Parse a unified diff string into structured FileDiff objects.

    Handles standard GitHub PR diffs including renames, binary files,
    and multi-hunk changes. Lines that don't fit the diff format are
    silently skipped rather than raising — real-world diffs from GitHub
    occasionally have quirks.
    """
    files: list[FileDiff] = []
    current_file: FileDiff | None = None
    current_hunk: DiffHunk | None = None
    new_line_num = 0

    for raw_line in diff_text.split("\n"):
        # New file header
        if raw_line.startswith("diff --git"):
            current_hunk = None
            continue

        if raw_line.startswith("+++ b/"):
            path = raw_line[6:]
            current_file = FileDiff(path=path)
            files.append(current_file)
            continue

        if raw_line.startswith("--- a/"):
            # Track the old path for rename detection
            if current_file and raw_line[6:] != current_file.path:
                current_file.is_renamed = True
                current_file.old_path = raw_line[6:]
            continue

        if raw_line.startswith("--- /dev/null"):
            if current_file:
                current_file.is_new = True
            continue

        if raw_line.startswith("+++ /dev/null"):
            if current_file:
                current_file.is_deleted = True
            continue

        # Hunk header
        match = HUNK_HEADER.match(raw_line)
        if match and current_file:
            new_line_num = int(match.group(2))
            current_hunk = DiffHunk(start_line=new_line_num, end_line=new_line_num)
            current_file.hunks.append(current_hunk)
            continue

        # Diff lines within a hunk
        if current_hunk is None:
            continue

        if raw_line.startswith("+"):
            current_hunk.lines.append(
                DiffLine(number=new_line_num, content=raw_line[1:], kind="add")
            )
            current_hunk.end_line = new_line_num
            new_line_num += 1

        elif raw_line.startswith("-"):
            current_hunk.lines.append(
                DiffLine(number=None, content=raw_line[1:], kind="remove")
            )

        elif raw_line.startswith(" "):
            current_hunk.lines.append(
                DiffLine(number=new_line_num, content=raw_line[1:], kind="context")
            )
            current_hunk.end_line = new_line_num
            new_line_num += 1

    logger.info(f"Parsed {len(files)} files from diff")
    return files


def should_skip_file(path: str, ignore_patterns: list[str]) -> bool:
    """Check if a file matches any of the configured ignore patterns."""
    from fnmatch import fnmatch
    return any(fnmatch(path, pattern) for pattern in ignore_patterns)
