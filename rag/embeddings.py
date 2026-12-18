"""Embedding interface plus the offline default.

Anything with fit / embed / state can be used. A hosted embedding model would
implement embed() with an API call, make fit() a no-op and return {} from state().
"""
from __future__ import annotations

from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class Embedder(Protocol):
    name: str

    def fit(self, texts: list[str]) -> None: ...
    def embed(self, texts: list[str]) -> np.ndarray: ...  # rows are L2-normalised
    def state(self) -> dict: ...  # JSON-serialisable, enough to rebuild the embedder


class TfidfEmbedder:
    """Character n-gram TF-IDF. Runs on CPU with no model download.

    Character n-grams match word variants ("investigate", "investigation") that
    exact-token BM25 misses, so the two rankers make different mistakes.
    """
    name = "tfidf-char-3-5"

    def __init__(self, max_features: int = 4096):
        self.max_features = max_features
        self._vec: TfidfVectorizer | None = None

    def _new(self, **kw) -> TfidfVectorizer:
        return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
                               lowercase=True, max_features=self.max_features, dtype=np.float32, **kw)

    def fit(self, texts: list[str]) -> None:
        self._vec = self._new()
        self._vec.fit(texts)

    def embed(self, texts: list[str]) -> np.ndarray:
        if self._vec is None:
            raise RuntimeError("embedder is not fitted")
        return self._vec.transform(texts).toarray().astype(np.float32)

    def state(self) -> dict:
        vocab = sorted(self._vec.vocabulary_, key=self._vec.vocabulary_.get)
        return {"name": self.name, "max_features": self.max_features,
                "vocabulary": vocab, "idf": [float(x) for x in self._vec.idf_]}

    @classmethod
    def from_state(cls, state: dict) -> "TfidfEmbedder":
        emb = cls(max_features=state["max_features"])
        emb._vec = emb._new(vocabulary={t: i for i, t in enumerate(state["vocabulary"])})
        emb._vec.idf_ = np.asarray(state["idf"], dtype=np.float64)
        return emb
