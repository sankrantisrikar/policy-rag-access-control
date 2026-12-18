"""Hybrid retrieval with the permission filter applied before any ranking.

Order of operations in Retriever.search:
  1. Ask the store for the chunks this role may read (SQL join on chunk_roles).
  2. Build BM25 and vector rankings over that candidate set only.
  3. Fuse the rankings with reciprocal rank fusion and return the top k.
A forbidden chunk never reaches a ranker, so it cannot be returned by mistake
and it cannot push a permitted chunk out of the top k.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from .embeddings import Embedder, TfidfEmbedder
from .store import Chunk, Store

MODES = ("bm25", "vector", "hybrid")
STOPWORDS = frozenset("""a an and are as at be but by can do does for from has have how i if in is it its
me my of on or our that the their there they this to was we what when where which who will with you your""".split())


def _stem(token: str) -> str:
    """Very light suffix stripping, so "harassed" and "harassment" share a token."""
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        token = token[:-1]
    for suffix in ("ment", "ing", "ed"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """score(d) = sum over rankings of 1 / (k + rank). Rank starts at 1."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float       # ranking score for the chosen mode. Only comparable within one query.
    confidence: float  # share of the query's IDF weight found in the chunk, 0 to 1. Refusal gate.


class _LexicalIndex:
    """BM25 index and term statistics for one permitted candidate set."""

    def __init__(self, candidates: list[Chunk]):
        tokens = [tokenize(c.search_text) for c in candidates]
        self.bm25 = BM25Okapi(tokens)
        self.token_sets = [set(t) for t in tokens]
        self.df: dict[str, int] = {}
        for token_set in self.token_sets:
            for token in token_set:
                self.df[token] = self.df.get(token, 0) + 1

    def coverage(self, query_tokens: list[str]) -> np.ndarray:
        """Per chunk: IDF-weighted fraction of query terms present. Unknown terms weigh most."""
        n = len(self.token_sets)
        idf = {t: math.log(1 + (n - self.df.get(t, 0) + 0.5) / (self.df.get(t, 0) + 0.5)) for t in set(query_tokens)}
        total = sum(idf.values())
        if total == 0:
            return np.zeros(n)
        return np.array([sum(w for t, w in idf.items() if t in ts) / total for ts in self.token_sets])


class Retriever:
    def __init__(self, store: Store, embedder: Embedder | None = None):
        self.store = store
        if embedder is None:
            state = store.get_meta("embedder_state")
            if state is None:
                raise RuntimeError("store has no embedder state. Run ingestion first.")
            embedder = TfidfEmbedder.from_state(json.loads(state))
        self.embedder = embedder
        self._index_cache: dict[tuple[str, ...], _LexicalIndex] = {}

    def _candidates(self, role: str) -> list[Chunk]:
        return self.store.chunks_for_role(role)

    def _index(self, candidates: list[Chunk]) -> _LexicalIndex:
        key = tuple(c.chunk_id for c in candidates)
        if key not in self._index_cache:  # one small index per distinct candidate set
            self._index_cache[key] = _LexicalIndex(candidates)
        return self._index_cache[key]

    def _bm25_scores(self, query: str, candidates: list[Chunk]) -> np.ndarray:
        return np.asarray(self._index(candidates).bm25.get_scores(tokenize(query)))

    def _vector_scores(self, query: str, candidates: list[Chunk]) -> np.ndarray:
        matrix = np.vstack([c.embedding for c in candidates])
        return matrix @ self.embedder.embed([query])[0]

    @staticmethod
    def _ranking(candidates: list[Chunk], scores: np.ndarray) -> list[str]:
        order = sorted(range(len(candidates)), key=lambda i: (-scores[i], candidates[i].chunk_id))
        return [candidates[i].chunk_id for i in order if scores[i] > 0]

    def search(self, query: str, role: str, k: int = 5, mode: str = "hybrid") -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        candidates = self._candidates(role)  # permission filter runs first
        if not candidates or not query.strip():
            return []
        coverage = self._index(candidates).coverage(tokenize(query))
        by_id = {c.chunk_id: (c, float(coverage[i])) for i, c in enumerate(candidates)}
        rankings = []
        if mode in ("bm25", "hybrid"):
            rankings.append(self._ranking(candidates, self._bm25_scores(query, candidates)))
        if mode in ("vector", "hybrid"):
            rankings.append(self._ranking(candidates, self._vector_scores(query, candidates)))
        fused = reciprocal_rank_fusion(rankings)[:k]
        return [Hit(by_id[cid][0], score, by_id[cid][1]) for cid, score in fused]
