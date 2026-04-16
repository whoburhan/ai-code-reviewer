"""Send code diffs to an LLM and parse the structured review output.

Supports both Anthropic (Claude) and OpenAI (GPT) as backends.
The LLM receives the diff hunk, related codebase context from RAG,
and a structured prompt asking for JSON output with specific fields.

We handle retries and JSON parsing failures gracefully — a flaky
API response shouldn't crash the entire review pipeline.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from loguru import logger


@dataclass
class ReviewComment:
    """A single review finding from the LLM."""
    line: int
    severity: str   # error, warning, info
    category: str   # bug, security, performance, readability, testing
    message: str
    suggestion: str = ""


@dataclass
class FileReview:
    """The LLM's complete review of one file's changes."""
    file_path: str
    comments: list[ReviewComment]
    summary: str


def _extract_json(text: str) -> dict | None:
    """Pull JSON from the LLM's response, handling common formatting issues.

    LLMs sometimes wrap JSON in markdown code fences or add preamble text.
    We try multiple extraction strategies before giving up.
    """
    # Strip markdown code fences if present
    text = re.sub(r"```json\s*", "", text)
    text = re.sub(r"```\s*$", "", text)
    text = text.strip()

    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try to find a JSON object in the text
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    return None


class LLMReviewer:
    """Orchestrates LLM calls for code review."""

    def __init__(
        self,
        provider: str = "anthropic",
        model: str = "claude-sonnet-4-20250514",
        max_tokens: int = 2048,
        temperature: float = 0.2,
    ):
        self.provider = provider
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._client = None

    def _get_client(self):
        """Lazy-init the API client."""
        if self._client is not None:
            return self._client

        if self.provider == "anthropic":
            import anthropic
            self._client = anthropic.Anthropic()
        elif self.provider == "openai":
            import openai
            self._client = openai.OpenAI()
        else:
            raise ValueError(f"Unknown LLM provider: {self.provider}")

        return self._client

    def review_hunk(
        self,
        diff_content: str,
        file_path: str,
        language: str,
        pr_title: str,
        pr_description: str,
        rag_context: str,
    ) -> FileReview:
        """Send a diff hunk to the LLM and parse the review.

        If the LLM returns malformed JSON or the API call fails,
        we return an empty review rather than crashing. The summary
        will note that some files couldn't be reviewed.
        """
        from src.prompts.templates import REVIEW_PROMPT, SYSTEM_PROMPT

        user_prompt = REVIEW_PROMPT.format(
            pr_title=pr_title,
            pr_description=pr_description,
            rag_context=rag_context or "No additional context available.",
            file_path=file_path,
            language=language,
            diff_content=diff_content,
        )

        try:
            response_text = self._call_llm(SYSTEM_PROMPT, user_prompt)
        except Exception as e:
            logger.error(f"LLM call failed for {file_path}: {e}")
            return FileReview(file_path=file_path, comments=[], summary="Review failed due to API error.")

        # Parse the structured response
        data = _extract_json(response_text)
        if data is None:
            logger.warning(f"Failed to parse LLM response for {file_path}")
            return FileReview(
                file_path=file_path,
                comments=[],
                summary="Review generated but response parsing failed.",
            )

        comments = []
        for item in data.get("comments", []):
            try:
                comments.append(ReviewComment(
                    line=int(item["line"]),
                    severity=item.get("severity", "info"),
                    category=item.get("category", "readability"),
                    message=item["message"],
                    suggestion=item.get("suggestion", ""),
                ))
            except (KeyError, TypeError, ValueError) as e:
                logger.warning(f"Skipping malformed comment: {e}")
                continue

        return FileReview(
            file_path=file_path,
            comments=comments,
            summary=data.get("summary", ""),
        )

    def generate_summary(
        self,
        pr_title: str,
        pr_description: str,
        file_summaries: str,
        files_changed: int,
        total_additions: int,
        total_deletions: int,
    ) -> str:
        """Generate the overall PR summary from per-file reviews."""
        from src.prompts.templates import SUMMARY_PROMPT, SYSTEM_PROMPT

        prompt = SUMMARY_PROMPT.format(
            pr_title=pr_title,
            pr_description=pr_description,
            file_summaries=file_summaries,
            files_changed=files_changed,
            total_additions=total_additions,
            total_deletions=total_deletions,
        )

        try:
            return self._call_llm(SYSTEM_PROMPT, prompt)
        except Exception as e:
            logger.error(f"Summary generation failed: {e}")
            return "Review summary could not be generated."

    def _call_llm(self, system: str, user: str) -> str:
        """Make the actual API call to the configured LLM provider."""
        client = self._get_client()

        if self.provider == "anthropic":
            response = client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            return response.content[0].text

        elif self.provider == "openai":
            response = client.chat.completions.create(
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            return response.choices[0].message.content

        raise ValueError(f"Unknown provider: {self.provider}")
