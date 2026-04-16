"""Vector store for retrieving relevant codebase context.

We use FAISS for the index and sentence-transformers for embeddings.
Both run locally — no API calls needed for retrieval, which keeps
latency low and avoids sending the entire codebase to an external
service.

The index is built once per repo (or per CI run) and queried once
per diff hunk during review. With a typical 5000-chunk codebase,
a query takes <10ms.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from loguru import logger

from src.rag.chunker import CodeChunk


class VectorStore:
    """FAISS-backed vector store for code chunks."""

    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2"):
        self._model_name = embedding_model
        self._model = None
        self._index = None
        self._chunks: list[CodeChunk] = []

    def _load_model(self):
        """Lazy-load the embedding model. Takes ~2s on first call."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self._model_name)
            logger.info(f"Loaded embedding model: {self._model_name}")

    def build_index(self, chunks: list[CodeChunk]) -> None:
        """Embed all chunks and build the FAISS index.

        This is the expensive step — encoding 5000 chunks takes about
        30 seconds on CPU. In a CI pipeline, you'd cache the index
        between runs and only re-index changed files.
        """
        import faiss

        self._load_model()
        self._chunks = chunks

        if not chunks:
            logger.warning("No chunks to index")
            return

        texts = [c.to_embedding_text() for c in chunks]
        embeddings = self._model.encode(texts, show_progress_bar=False)
        embeddings = np.array(embeddings, dtype="float32")

        # Normalize for cosine similarity via inner product
        faiss.normalize_L2(embeddings)

        dimension = embeddings.shape[1]
        self._index = faiss.IndexFlatIP(dimension)
        self._index.add(embeddings)

        logger.info(f"Built FAISS index: {len(chunks)} vectors, dim={dimension}")

    def query(self, text: str, top_k: int = 5) -> list[CodeChunk]:
        """Find the most relevant chunks for a given query text.

        The query is typically a diff hunk — we embed it and find the
        closest chunks in the codebase. This gives the LLM context
        about related functions, classes, and patterns.
        """
        import faiss

        if self._index is None or not self._chunks:
            return []

        self._load_model()

        query_vec = self._model.encode([text])
        query_vec = np.array(query_vec, dtype="float32")
        faiss.normalize_L2(query_vec)

        k = min(top_k, len(self._chunks))
        scores, indices = self._index.search(query_vec, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            chunk = self._chunks[idx]
            results.append(chunk)

        return results

    def save(self, path: str | Path) -> None:
        """Persist the index and chunk metadata to disk."""
        import faiss
        import json

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        if self._index is not None:
            faiss.write_index(self._index, str(path / "index.faiss"))

        metadata = [
            {
                "content": c.content,
                "file_path": c.file_path,
                "start_line": c.start_line,
                "end_line": c.end_line,
                "chunk_type": c.chunk_type,
            }
            for c in self._chunks
        ]
        (path / "chunks.json").write_text(json.dumps(metadata))
        logger.info(f"Saved index to {path}")

    def load(self, path: str | Path) -> None:
        """Load a previously saved index from disk."""
        import faiss
        import json

        path = Path(path)
        index_path = path / "index.faiss"
        chunks_path = path / "chunks.json"

        if not index_path.exists() or not chunks_path.exists():
            logger.warning(f"No saved index found at {path}")
            return

        self._index = faiss.read_index(str(index_path))
        metadata = json.loads(chunks_path.read_text())
        self._chunks = [
            CodeChunk(**m) for m in metadata
        ]
        logger.info(f"Loaded index: {len(self._chunks)} chunks")
