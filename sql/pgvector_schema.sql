-- PostgreSQL plus pgvector schema.
-- NOT RUN in this repository. No PostgreSQL server was available. Treat as unverified.
-- It mirrors the SQLite schema in rag/store.py. Set the vector size to match the embedding model.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
    doc_id      TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    department  TEXT NOT NULL
);

CREATE TABLE chunks (
    chunk_id    TEXT PRIMARY KEY,
    doc_id      TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    ord         INTEGER NOT NULL,
    text        TEXT NOT NULL,
    embedding   vector(1024) NOT NULL,                 -- size depends on the hosted model
    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
);

CREATE TABLE chunk_roles (
    chunk_id    TEXT NOT NULL REFERENCES chunks(chunk_id) ON DELETE CASCADE,
    role        TEXT NOT NULL,
    PRIMARY KEY (chunk_id, role)
);
CREATE INDEX idx_chunk_roles_role ON chunk_roles(role);
CREATE INDEX idx_chunks_embedding ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX idx_chunks_tsv ON chunks USING gin (tsv);

CREATE TABLE audit_log (
    id                  BIGSERIAL PRIMARY KEY,
    ts                  TIMESTAMPTZ NOT NULL DEFAULT now(),
    "user"              TEXT NOT NULL,
    role                TEXT NOT NULL,
    question            TEXT NOT NULL,
    retrieved_chunk_ids JSONB NOT NULL,
    retrieved_doc_ids   JSONB NOT NULL,
    cited_doc_ids       JSONB NOT NULL,
    refused             BOOLEAN NOT NULL,
    answerer            TEXT NOT NULL
);

-- Vector search with the role filter in the same statement.
-- $1 = query embedding, $2 = role, $3 = k
--
-- SELECT c.chunk_id, c.doc_id, c.text, 1 - (c.embedding <=> $1) AS cosine
-- FROM chunks c
-- WHERE EXISTS (SELECT 1 FROM chunk_roles r WHERE r.chunk_id = c.chunk_id AND r.role = $2)
-- ORDER BY c.embedding <=> $1
-- LIMIT $3;
--
-- Caveat to check before relying on this: with an approximate index (HNSW), the planner can
-- apply the WHERE clause to rows that come out of the index scan. A selective filter can then
-- return fewer than k rows. That costs recall. It does not leak, because forbidden rows are
-- still removed inside the database. Options to test: exact scan for small role partitions,
-- partial indexes per role, or pgvector iterative index scans.
--
-- Defence in depth: enable row-level security on chunks, so a query that forgets the filter
-- returns nothing instead of everything.
--
-- ALTER TABLE chunks ENABLE ROW LEVEL SECURITY;
-- CREATE POLICY chunks_by_role ON chunks USING (
--     EXISTS (SELECT 1 FROM chunk_roles r
--             WHERE r.chunk_id = chunks.chunk_id AND r.role = current_setting('app.role'))
-- );
