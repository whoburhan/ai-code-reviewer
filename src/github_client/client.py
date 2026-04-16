"""Interact with the GitHub API to fetch PRs and post review comments.

This wraps PyGithub with the specific operations our review pipeline
needs. We separate the API layer so the rest of the codebase doesn't
import PyGithub directly — makes testing easier and isolates rate
limit handling in one place.
"""

from __future__ import annotations

from dataclasses import dataclass

from github import Auth, Github, GithubException
from loguru import logger


@dataclass
class ReviewComment:
    """A single inline comment to post on a PR."""
    path: str
    line: int
    body: str
    side: str = "RIGHT"  # RIGHT = new file side


@dataclass
class ReviewSummary:
    """The top-level review comment with an overall assessment."""
    body: str
    event: str = "COMMENT"  # COMMENT | APPROVE | REQUEST_CHANGES


class GitHubClient:
    """Minimal wrapper around GitHub's PR review API."""

    def __init__(self, token: str):
        auth = Auth.Token(token)
        self.gh = Github(auth=auth)

    def get_pr_diff(self, repo_name: str, pr_number: int) -> str:
        """Fetch the raw unified diff for a pull request.

        We use the media type header to get the diff format directly
        rather than parsing the files list, which preserves hunk
        structure and context lines.
        """
        repo = self.gh.get_repo(repo_name)
        pr = repo.get_pull(pr_number)

        # PyGithub doesn't expose the diff directly, so we grab it
        # via the raw API with the diff media type
        headers, data = repo._requester.requestJsonAndCheck(
            "GET",
            pr.url,
            headers={"Accept": "application/vnd.github.v3.diff"},
        )
        # The diff comes back as a string when using the diff media type
        # but requestJsonAndCheck may return it differently
        if isinstance(data, str):
            return data

        # Fallback: fetch via URL
        import urllib.request
        req = urllib.request.Request(
            f"https://api.github.com/repos/{repo_name}/pulls/{pr_number}",
            headers={
                "Authorization": f"token {self.gh._Github__requester._Requester__authorizationHeader.split()[-1]}",
                "Accept": "application/vnd.github.v3.diff",
            },
        )
        with urllib.request.urlopen(req) as resp:
            return resp.read().decode("utf-8")

    def get_pr_info(self, repo_name: str, pr_number: int) -> dict:
        """Fetch PR metadata: title, description, author, base branch."""
        repo = self.gh.get_repo(repo_name)
        pr = repo.get_pull(pr_number)
        return {
            "title": pr.title,
            "body": pr.body or "",
            "author": pr.user.login,
            "base_branch": pr.base.ref,
            "head_branch": pr.head.ref,
            "changed_files": pr.changed_files,
            "additions": pr.additions,
            "deletions": pr.deletions,
        }

    def post_review(
        self,
        repo_name: str,
        pr_number: int,
        summary: ReviewSummary,
        comments: list[ReviewComment],
    ) -> None:
        """Post a full review with inline comments and a summary.

        GitHub's review API lets us batch all comments into a single
        review event, which is cleaner than posting them individually
        (one notification instead of N).
        """
        repo = self.gh.get_repo(repo_name)
        pr = repo.get_pull(pr_number)
        commit = pr.get_commits().reversed[0]

        # Format comments for the API
        review_comments = []
        for c in comments:
            review_comments.append({
                "path": c.path,
                "line": c.line,
                "side": c.side,
                "body": c.body,
            })

        try:
            pr.create_review(
                commit=commit,
                body=summary.body,
                event=summary.event,
                comments=review_comments,
            )
            logger.info(
                f"Posted review with {len(comments)} inline comments "
                f"on {repo_name}#{pr_number}"
            )
        except GithubException as e:
            logger.error(f"Failed to post review: {e}")
            # If batch fails (often due to line number mismatches on
            # already-changed files), fall back to a summary-only review
            try:
                pr.create_issue_comment(summary.body)
                logger.info("Fell back to posting summary as issue comment")
            except GithubException as fallback_err:
                logger.error(f"Fallback comment also failed: {fallback_err}")

    def close(self) -> None:
        self.gh.close()
