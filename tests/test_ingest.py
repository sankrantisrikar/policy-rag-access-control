import pytest

from rag.ingest import chunk_text, load_corpus, parse_document
from conftest import ROOT, ROLES


def test_corpus_size_and_departments():
    docs = load_corpus(ROOT / "corpus")
    assert 25 <= len(docs) <= 35
    assert {d.department for d in docs} == {"engineering", "hr", "finance", "all-staff"}


def test_every_chunk_carries_its_document_metadata(store, allowed_by_doc):
    chunks = store.all_chunks_unfiltered()
    assert len(chunks) >= len(allowed_by_doc)
    for c in chunks:
        assert c.doc_id in allowed_by_doc
        assert c.chunk_id.startswith(c.doc_id + "#")
        assert c.title and c.department and c.text
        assert set(c.allowed_roles) == allowed_by_doc[c.doc_id]
        assert set(c.allowed_roles) <= set(ROLES)
        assert c.embedding.ndim == 1 and c.embedding.size > 0


def test_document_without_roles_is_rejected():
    text = "---\ndoc_id: X-1\ntitle: T\ndepartment: hr\nallowed_roles:\n---\nbody"
    with pytest.raises(ValueError):
        parse_document(text)


def test_chunking_keeps_all_text_and_respects_size():
    body = "\n\n".join(" ".join(["word"] * 50) for _ in range(4))
    chunks = chunk_text(body, max_words=90)
    assert len(chunks) == 4
    assert sum(len(c.split()) for c in chunks) == 200
