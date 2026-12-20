"""Task 3: meaning search with embeddings.

Level 1: cosine_similarity            -> how close are two lists of numbers?
Level 2: DenseRetriever.build/search  -> embed every chunk once, then find the closest to the question
Level 3: caching, other models, and combining with BM25 (reciprocal_rank_fusion)
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


# ----------------------------------------------------------------------------
# Level 1
# ----------------------------------------------------------------------------
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Calculate cosine similarity between two vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return float(np.dot(a, b) / (norm_a * norm_b))


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """Normalize each row while keeping zero rows unchanged."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1

    return matrix / norms


# ----------------------------------------------------------------------------
# The embedding model (given)
# ----------------------------------------------------------------------------
class SentenceTransformerEncoder:
    """Turns a list of texts into a (len(texts), dim) numpy array."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str], batch_size: int = 64, show_progress: bool = False) -> np.ndarray:
        return np.asarray(self.model.encode(texts, batch_size=batch_size,
                                            show_progress_bar=show_progress, convert_to_numpy=True))


# ----------------------------------------------------------------------------
# Level 2
# -------------------------------
class DenseRetriever:
    name = "dense"

    def __init__(self, chunks, encoder, cache_dir: Path | None = None, query_prefix: str = ""):
        self.chunks = chunks
        self.encoder = encoder
        self.cache_dir = cache_dir
        self.query_prefix = query_prefix
        self.matrix = self.build()

    def build(self) -> np.ndarray:
        """Load cached embeddings or compute and save them."""
        cache_path = self._cache_path()

        if cache_path is not None and cache_path.exists():
            print(f"Loading embeddings from cache: {cache_path}")
            return np.load(cache_path)

        texts = [c.index_text() for c in self.chunks]
        matrix = self.encoder.encode(texts, show_progress=True)
        matrix = normalize_rows(matrix)

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, matrix)
            print(f"Saved embeddings to cache: {cache_path}")

        return matrix

    def _cache_path(self) -> Path | None:
        """Generate a cache filename based on the model and corpus."""
        if self.cache_dir is None:
            return None

        h = hashlib.md5()
        h.update(getattr(self.encoder, "model_name", type(self.encoder).__name__).encode())

        for c in self.chunks:
            h.update(c.id.encode())
            h.update(c.index_text().encode())

        return Path(self.cache_dir) / f"{h.hexdigest()[:16]}.npy"

    def search(self, query: str, k: int = 5):
        """Find the k most semantically similar chunks."""
        query_vector = self.encoder.encode(
            [self.query_prefix + query]
        )[0]

        query_vector = normalize_rows(query_vector.reshape(1, -1))[0]
        similarities = self.matrix @ query_vector
        top_indices = np.argsort(similarities)[::-1][:k]

        return [
            (self.chunks[i], float(similarities[i]))
            for i in top_indices
        ]


def reciprocal_rank_fusion(
    rankings: list[list[str]], k: int = 60
) -> list[tuple[str, float]]:
    """Combine ranked lists using reciprocal rank fusion."""
    scores = {}
    first_seen = {}
    order = 0

    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (k + rank)

            if chunk_id not in first_seen:
                first_seen[chunk_id] = order
                order += 1

    return sorted(
        scores.items(),
        key=lambda item: (-item[1], first_seen[item[0]])
    )


class HybridRetriever:
    """BM25 + dense, merged with reciprocal rank fusion (given; uses your function)."""
    name = "hybrid"

    def __init__(self, bm25_retriever, dense_retriever, depth: int = 30):
        self.a, self.b, self.depth = bm25_retriever, dense_retriever, depth
        self.by_id = {c.id: c for c in bm25_retriever.chunks}

    def search(self, query: str, k: int = 5):
        ra = [c.id for c, _ in self.a.search(query, self.depth)]
        rb = [c.id for c, _ in self.b.search(query, self.depth)]
        return [(self.by_id[cid], s) for cid, s in reciprocal_rank_fusion([ra, rb])[:k]]
