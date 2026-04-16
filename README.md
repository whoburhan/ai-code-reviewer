# AI Code Review Agent

An LLM-powered tool that reviews pull requests, catches bugs, suggests improvements, and auto-generates test cases. Works as a CLI tool or a GitHub Action.

## What It Does

Point it at a pull request. It will:
1. Fetch the diff and parse changed files into reviewable hunks
2. Index the repo's codebase into a vector store for context (RAG)
3. Send each hunk to an LLM alongside relevant code from the repo
4. Post inline comments on specific lines + a summary review

The reviews are context-aware — the agent understands your codebase, not just the diff in isolation.

## Quick Start

```bash
# Install
pip install -r requirements.txt

# Set your API keys
export GITHUB_TOKEN="ghp_..."
export ANTHROPIC_API_KEY="sk-ant-..."  # or OPENAI_API_KEY

# Review a PR
python -m src.cli review --repo owner/repo --pr 42

# Index a repo first (optional, improves context quality)
python -m src.cli index --repo-path ./your-repo

# Review with local repo context
python -m src.cli review --repo owner/repo --pr 42 --repo-path ./your-repo
```

## GitHub Action

```yaml
# .github/workflows/ai-review.yml
name: AI Code Review
on: [pull_request]
jobs:
  review:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 0
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install -r requirements.txt
      - run: python -m src.cli review --repo ${{ github.repository }} --pr ${{ github.event.pull_request.number }} --repo-path .
        env:
          GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}
          ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
```

## Architecture

```
PR Diff → Diff Parser → Hunk Extraction
                              ↓
Repo Codebase → Chunker → FAISS Vector Store → RAG Retrieval
                              ↓
                    LLM Review Engine (Claude/GPT)
                              ↓
                    Comment Formatter → GitHub PR Comments
```

## Project Structure

```
├── src/
│   ├── cli.py                  # CLI entry point
│   ├── reviewer.py             # Orchestrates the full review pipeline
│   ├── parsers/
│   │   └── diff_parser.py      # Unified diff → structured hunks
│   ├── github_client/
│   │   └── client.py           # GitHub API: fetch PRs, post comments
│   ├── rag/
│   │   ├── chunker.py          # Split source files into embeddable chunks
│   │   └── vector_store.py     # FAISS index for codebase search
│   ├── llm/
│   │   └── reviewer.py         # LLM integration with structured output
│   └── prompts/
│       └── templates.py        # Review prompt templates
├── tests/
├── configs/
│   └── review_config.yaml      # Severity thresholds, ignored patterns
└── .github/workflows/
    └── ai-review.yml           # GitHub Action for automated reviews
```

## Configuration

Edit `configs/review_config.yaml` to control what gets reviewed:

```yaml
# Skip generated files, lock files, etc.
ignore_patterns:
  - "*.lock"
  - "*.min.js"
  - "package-lock.json"

# Only flag issues above this severity
min_severity: "warning"  # info | warning | error

# Max comments per PR (avoid spamming)
max_comments: 15
```

## Running Tests

```bash
pytest tests/ -v
```

## License

MIT
