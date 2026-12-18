"""Read policy documents, chunk them, tag every chunk with metadata, store them.

Usage: python -m rag.ingest [--corpus corpus] [--db rag.db]
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from .config import Settings
from .embeddings import Embedder, TfidfEmbedder
from .store import Store

REQUIRED = ("doc_id", "title", "department", "allowed_roles")
DEPARTMENTS = {"engineering", "hr", "finance", "all-staff"}


@dataclass
class Document:
    doc_id: str
    title: str
    department: str
    allowed_roles: list[str]
    body: str


def parse_document(text: str, source: str = "<string>") -> Document:
    """Parse a file with a '---' front matter block of 'key: value' lines."""
    if not text.startswith("---"):
        raise ValueError(f"{source}: missing front matter")
    _, header, body = text.split("---", 2)
    meta = {}
    for line in header.strip().splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    missing = [k for k in REQUIRED if not meta.get(k)]
    if missing:
        raise ValueError(f"{source}: missing metadata {missing}")
    if meta["department"] not in DEPARTMENTS:
        raise ValueError(f"{source}: unknown department {meta['department']!r}")
    roles = sorted({r.strip() for r in meta["allowed_roles"].split(",") if r.strip()})
    if not roles:
        raise ValueError(f"{source}: allowed_roles is empty")  # fail closed, never default to public
    return Document(meta["doc_id"], meta["title"], meta["department"], roles, body.strip())


def load_corpus(corpus_dir: str | Path) -> list[Document]:
    docs = [parse_document(p.read_text(encoding="utf-8"), p.name) for p in sorted(Path(corpus_dir).glob("*.md"))]
    ids = [d.doc_id for d in docs]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate doc_id in corpus")
    return docs


def chunk_text(body: str, max_words: int = 90) -> list[str]:
    """Paragraph-based chunks. Paragraphs are merged until max_words is reached."""
    chunks: list[str] = []
    current: list[str] = []
    for para in (p.strip() for p in body.split("\n\n")):
        if not para:
            continue
        if current and len(" ".join(current + [para]).split()) > max_words:
            chunks.append(" ".join(current))
            current = []
        current.append(para)
    if current:
        chunks.append(" ".join(current))
    return chunks


def ingest(store: Store, corpus_dir: str | Path, embedder: Embedder | None = None) -> dict:
    """Rebuild the corpus tables from corpus_dir. The audit log is left untouched."""
    embedder = embedder or TfidfEmbedder()
    docs = load_corpus(corpus_dir)
    pending = []  # (chunk_id, doc, ord, text)
    for doc in docs:
        for i, text in enumerate(chunk_text(doc.body)):
            pending.append((f"{doc.doc_id}#{i}", doc, i, text))
    search_texts = [f"{doc.title}. {text}" for _, doc, _, text in pending]
    embedder.fit(search_texts)
    vectors = embedder.embed(search_texts)

    store.reset_corpus()
    for doc in docs:
        store.add_document(doc.doc_id, doc.title, doc.department)
    for (chunk_id, doc, i, text), vec in zip(pending, vectors):
        store.add_chunk(chunk_id, doc.doc_id, i, text, vec, doc.allowed_roles)
    store.set_meta("embedder_state", json.dumps(embedder.state()))
    return {"documents": len(docs), "chunks": len(pending), "embedder": embedder.name}


def main() -> None:
    settings = Settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=settings.corpus_dir)
    parser.add_argument("--db", default=settings.db_path)
    args = parser.parse_args()
    print(json.dumps(ingest(Store(args.db), args.corpus)))


if __name__ == "__main__":
    main()
