import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.ingest import ingest, load_corpus  # noqa: E402
from rag.retrieval import Retriever  # noqa: E402
from rag.store import Store  # noqa: E402

ROLES = ("engineer", "hr", "finance")


@pytest.fixture()
def store():
    s = Store(":memory:")
    ingest(s, ROOT / "corpus")
    return s


@pytest.fixture()
def retriever(store):
    return Retriever(store)


@pytest.fixture(scope="session")
def allowed_by_doc():
    """Ground truth read from the corpus files, independent of the store."""
    return {d.doc_id: set(d.allowed_roles) for d in load_corpus(ROOT / "corpus")}


@pytest.fixture(scope="session")
def questions():
    path = ROOT / "evals" / "questions.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
