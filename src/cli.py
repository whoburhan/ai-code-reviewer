"""CLI for the AI code review agent.

Two commands:
  review  — Review a GitHub PR
  index   — Pre-build the vector store for a repo
"""

import click
from loguru import logger


@click.group()
def cli():
    """AI-powered code review agent."""
    pass


@cli.command()
@click.option("--repo", required=True, help="GitHub repo (owner/name)")
@click.option("--pr", required=True, type=int, help="Pull request number")
@click.option("--repo-path", default=None, help="Local repo path for RAG context")
@click.option("--config", default="configs/review_config.yaml", help="Config file path")
@click.option("--dry-run", is_flag=True, help="Print review instead of posting")
def review(repo: str, pr: int, repo_path: str | None, config: str, dry_run: bool):
    """Review a GitHub pull request."""
    from src.reviewer import review_pr

    result = review_pr(
        repo_name=repo,
        pr_number=pr,
        repo_path=repo_path,
        config_path=config,
        dry_run=dry_run,
    )
    logger.info(
        f"Review complete: {result['files_reviewed']} files, "
        f"{result['comments']} comments"
    )


@cli.command()
@click.option("--repo-path", required=True, help="Path to local repo checkout")
@click.option("--output", default=".faiss_index", help="Where to save the index")
@click.option("--config", default="configs/review_config.yaml", help="Config file path")
def index(repo_path: str, output: str, config: str):
    """Pre-build the FAISS vector index for a repository."""
    import yaml
    from src.rag.chunker import index_directory
    from src.rag.vector_store import VectorStore

    with open(config) as f:
        cfg = yaml.safe_load(f)

    rag_cfg = cfg["rag"]
    chunks = index_directory(repo_path, rag_cfg["chunk_size"])

    store = VectorStore(rag_cfg["embedding_model"])
    store.build_index(chunks)
    store.save(output)

    click.echo(f"Index saved to {output} ({len(chunks)} chunks)")


if __name__ == "__main__":
    cli()
