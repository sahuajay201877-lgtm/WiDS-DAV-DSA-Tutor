"""Task 2: keyword search, built from scratch."""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "of", "to", "in", "on", "for",
    "and", "or", "it", "this", "that", "with", "as", "by", "at", "from", "we", "you", "i",
    "how", "what", "why", "when", "which", "do", "does", "can", "if", "then", "so", "its",
    "there", "their", "these", "those", "will", "would", "should", "into", "than", "not", "but",
    "me", "my", "our", "us", "use", "using",
}


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase tokens and remove stopwords."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [token for token in tokens if token not in STOPWORDS]


def overlap_score(query_tokens: list[str], doc_tokens: list[str]) -> int:
    """Count distinct query words appearing in the document."""
    return len(set(query_tokens) & set(doc_tokens))


class BM25:
    """BM25 scoring over a list of tokenized documents."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b

    def fit(self, docs_tokens: list[list[str]]) -> "BM25":
        """Precompute document statistics and an inverted index."""
        self.N = len(docs_tokens)
        self.doc_lens = np.array([len(doc) for doc in docs_tokens])
        self.avgdl = float(np.mean(self.doc_lens)) if self.N > 0 else 0.0

        self.tfs = [Counter(doc) for doc in docs_tokens]

        self.df = Counter()
        for doc in docs_tokens:
            self.df.update(set(doc))

        self.idf = {
            token: self._idf(df)
            for token, df in self.df.items()
        }

        self.inverted_index = {}

        for token in self.df:
            doc_indices = []
            term_frequencies = []

            for i, tf in enumerate(self.tfs):
                if token in tf:
                    doc_indices.append(i)
                    term_frequencies.append(tf[token])

            self.inverted_index[token] = (
                np.array(doc_indices, dtype=int),
                np.array(term_frequencies, dtype=float),
            )

        return self

    def _idf(self, df: int) -> float:
        """Calculate inverse document frequency."""
        return math.log(
            1 + (self.N - df + 0.5) / (df + 0.5)
        )

    def score(self, query_tokens: list[str]) -> np.ndarray:
        """Return BM25 scores using vectorized scoring."""
        scores = np.zeros(self.N)

        if self.avgdl == 0:
            return scores

        for token in query_tokens:
            if token not in self.inverted_index:
                continue

            doc_indices, tfs = self.inverted_index[token]
            idf = self.idf[token]

            lengths = self.doc_lens[doc_indices]

            denominator = tfs + self.k1 * (
                1 - self.b + self.b * lengths / self.avgdl
            )

            scores[doc_indices] += (
                idf * tfs * (self.k1 + 1) / denominator
            )

        return scores

    def top_k(
        self, query_tokens: list[str], k: int = 5
    ) -> list[tuple[int, float]]:
        """Return the k highest-scoring documents."""
        scores = self.score(query_tokens)

        ranked = sorted(
            enumerate(scores),
            key=lambda item: (-item[1], item[0])
        )

        return [(i, float(score)) for i, score in ranked[:k]]


class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks, k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.bm25 = BM25(k1, b).fit(
            [tokenize(c.index_text()) for c in chunks]
        )

    def search(self, query: str, k: int = 5):
        """Return [(chunk, score), ...] best first."""
        return [
            (self.chunks[i], s)
            for i, s in self.bm25.top_k(tokenize(query), k)
        ]