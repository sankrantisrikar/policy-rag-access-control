"""Runtime settings. Every value can be overridden with an environment variable."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Settings:
    db_path: str = field(default_factory=lambda: os.getenv("RAG_DB_PATH", str(ROOT / "rag.db")))
    corpus_dir: str = field(default_factory=lambda: os.getenv("RAG_CORPUS_DIR", str(ROOT / "corpus")))
    users_path: str = field(default_factory=lambda: os.getenv("RAG_USERS_PATH", str(ROOT / "config" / "users.json")))
    # "extractive" runs offline. "llm" needs ANTHROPIC_API_KEY.
    answerer: str = field(default_factory=lambda: os.getenv("RAG_ANSWERER", "extractive"))
    retrieval_mode: str = field(default_factory=lambda: os.getenv("RAG_RETRIEVAL_MODE", "hybrid"))
    top_k: int = field(default_factory=lambda: int(os.getenv("RAG_TOP_K", "5")))
    # Minimum query term coverage of the best passage (0 to 1). Below it the assistant refuses.
    # 0.3 was picked from the sweep in evals/results.json. See README, "Known limitations".
    refusal_threshold: float = field(default_factory=lambda: float(os.getenv("RAG_REFUSAL_THRESHOLD", "0.3")))
