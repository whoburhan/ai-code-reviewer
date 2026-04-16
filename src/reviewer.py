"""Orchestrate the full code review pipeline.

This is the central coordinator. It:
1. Fetches the PR diff from GitHub
2. Parses it into file-level hunks
3. Optionally retrieves related code from the vector store
4. Sends each file's changes to the LLM for review
5. Formats and posts the results back to GitHub

Each step is independent and testable. The orchestrator just wires
them together in the right order.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from loguru import logger
from rich.console import Console
from rich.table import Table

from src.github_client.client import (
    GitHubClient,
    ReviewComment as GHReviewComment,
    ReviewSummary,
)
from src.llm.reviewer import LLMReviewer
from src.parsers.diff_parser import parse_diff, should_skip_file
from src.rag.chunker import index_directory
from src.rag.vector_store import VectorStore

console = Console()


def load_config(config_path: str = "configs/review_config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def review_pr(
    repo_name: str,
    pr_number: int,
    repo_path: str | None = None,
    config_path: str = "configs/review_config.yaml",
    dry_run: bool = False,
) -> dict:
    """Run the full review pipeline on a pull request.

    Args:
        repo_name: GitHub repo in "owner/name" format
        pr_number: PR number to review
        repo_path: Local checkout path for RAG indexing (optional)
        config_path: Path to review config YAML
        dry_run: If True, print results instead of posting to GitHub

    Returns:
        Dict with review results for inspection or testing
    """
    config = load_config(config_path)
    github_token = _get_env("GITHUB_TOKEN")

    # Step 1: Fetch PR info and diff
    logger.info(f"Fetching PR #{pr_number} from {repo_name}")
    gh = GitHubClient(github_token)
    pr_info = gh.get_pr_info(repo_name, pr_number)
    diff_text = gh.get_pr_diff(repo_name, pr_number)

    console.print(f"\n[bold]Reviewing:[/bold] {pr_info['title']}")
    console.print(
        f"  {pr_info['changed_files']} files, "
        f"+{pr_info['additions']} / -{pr_info['deletions']}"
    )

    # Step 2: Parse the diff
    file_diffs = parse_diff(diff_text)
    ignore_patterns = config.get("ignore_patterns", [])
    file_diffs = [
        f for f in file_diffs
        if not should_skip_file(f.path, ignore_patterns) and not f.is_deleted
    ]
    logger.info(f"Reviewing {len(file_diffs)} files (after filtering)")

    # Step 3: Build RAG index if we have a local checkout
    vector_store = VectorStore(config["rag"]["embedding_model"])
    if repo_path:
        logger.info(f"Indexing codebase at {repo_path}")
        chunks = index_directory(repo_path, config["rag"]["chunk_size"])
        vector_store.build_index(chunks)

    # Step 4: Review each file
    llm_config = config["llm"]
    llm = LLMReviewer(
        provider=llm_config["provider"],
        model=llm_config["model"],
        max_tokens=llm_config["max_tokens"],
        temperature=llm_config["temperature"],
    )

    all_comments: list[GHReviewComment] = []
    file_summaries = []
    max_comments = config.get("max_comments", 15)

    for file_diff in file_diffs:
        # Skip very large files
        total_lines = sum(h.end_line - h.start_line for h in file_diff.hunks)
        if total_lines > config.get("max_file_lines", 1000):
            logger.info(f"Skipping {file_diff.path} — too large ({total_lines} lines)")
            file_summaries.append(f"**{file_diff.path}**: Skipped (too large)")
            continue

        # Combine all hunks for this file into one review
        diff_content = "\n\n".join(h.to_text() for h in file_diff.hunks)

        # Retrieve relevant codebase context
        rag_context = ""
        if vector_store._index is not None:
            related_chunks = vector_store.query(
                diff_content, top_k=config["rag"]["top_k"]
            )
            rag_context = "\n\n---\n\n".join(
                f"```{c.file_path} (lines {c.start_line}-{c.end_line})\n{c.content}\n```"
                for c in related_chunks
            )

        # Send to LLM
        console.print(f"  Reviewing [cyan]{file_diff.path}[/cyan]...")
        review = llm.review_hunk(
            diff_content=diff_content,
            file_path=file_diff.path,
            language=file_diff.language,
            pr_title=pr_info["title"],
            pr_description=pr_info["body"],
            rag_context=rag_context,
        )

        # Collect comments above severity threshold
        min_severity = config.get("min_severity", "warning")
        severity_rank = {"info": 0, "warning": 1, "error": 2}
        min_rank = severity_rank.get(min_severity, 1)

        for comment in review.comments:
            if severity_rank.get(comment.severity, 0) >= min_rank:
                body = f"**{comment.severity.upper()}** ({comment.category}): {comment.message}"
                if comment.suggestion:
                    body += f"\n\n**Suggestion:**\n```\n{comment.suggestion}\n```"

                all_comments.append(GHReviewComment(
                    path=file_diff.path,
                    line=comment.line,
                    body=body,
                ))

        if review.summary:
            file_summaries.append(f"**{file_diff.path}**: {review.summary}")

    # Cap comments to avoid spamming
    if len(all_comments) > max_comments:
        logger.info(f"Capping comments from {len(all_comments)} to {max_comments}")
        # Prioritize errors over warnings
        all_comments.sort(key=lambda c: 0 if "ERROR" in c.body else 1)
        all_comments = all_comments[:max_comments]

    # Step 5: Generate overall summary
    summary_text = llm.generate_summary(
        pr_title=pr_info["title"],
        pr_description=pr_info["body"],
        file_summaries="\n".join(file_summaries),
        files_changed=pr_info["changed_files"],
        total_additions=pr_info["additions"],
        total_deletions=pr_info["deletions"],
    )

    # Step 6: Post or print
    if dry_run:
        _print_results(all_comments, summary_text)
    else:
        summary = ReviewSummary(body=summary_text)
        gh.post_review(repo_name, pr_number, summary, all_comments)
        console.print(f"\n[green]Review posted with {len(all_comments)} comments[/green]")

    gh.close()

    return {
        "comments": len(all_comments),
        "files_reviewed": len(file_diffs),
        "summary": summary_text,
    }


def _print_results(comments: list[GHReviewComment], summary: str) -> None:
    """Print review results to the console for dry runs."""
    console.print("\n[bold]Review Summary[/bold]")
    console.print(summary)

    if comments:
        table = Table(title="Review Comments")
        table.add_column("File", style="cyan")
        table.add_column("Line", justify="right")
        table.add_column("Comment")

        for c in comments:
            # Truncate long comments for the table
            short_body = c.body[:120] + "..." if len(c.body) > 120 else c.body
            table.add_row(c.path, str(c.line), short_body)

        console.print(table)
    else:
        console.print("\n[green]No issues found![/green]")


def _get_env(name: str) -> str:
    import os
    value = os.environ.get(name)
    if not value:
        raise EnvironmentError(
            f"Missing required environment variable: {name}. "
            f"Set it with: export {name}=your_value"
        )
    return value
