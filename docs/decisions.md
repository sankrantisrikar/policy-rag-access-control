# ADR 001: Where to enforce document permissions

Status: accepted for this prototype.

## Context

The assistant serves three roles from one corpus. Some documents are restricted, and restricted documents share topics with public ones. We need to pick the point in the pipeline where a role's access is enforced.

Requirements:

- A chunk the role may not read must never reach the answer step.
- The audit log should never have to record a forbidden chunk as "retrieved".
- Changing a document's roles should take effect without rebuilding everything.
- The design should carry over to PostgreSQL plus pgvector.

## Options

### Option A: filter before retrieval

Select the chunks the role may read first (a SQL join on `chunk_roles`). Run BM25 and vector ranking over that set only.

- Good: forbidden chunks are never scored. There is no later step that can forget to remove them.
- Good: the top k is always k permitted chunks, if that many match.
- Good: BM25 term statistics come from the permitted set only, so rare words in restricted documents do not influence ranking for other roles.
- Cost: lexical statistics differ per role. This code keeps one small BM25 index per distinct permitted set, in memory.
- Cost: with approximate vector indexes, a selective filter can cut recall. This needs testing on pgvector. It is not tested here.

### Option B: filter after retrieval

Rank over everything. Drop forbidden chunks from the result list.

- Good: one index, simple to build, works with any search backend.
- Bad: forbidden chunks are loaded and scored on every query. Safety depends on one line of code that every caller must run. Reranking, caching, logging or debugging code added between ranking and filtering can see restricted text.
- Bad: forbidden chunks can take slots in the top k. After filtering, fewer than k remain. `tests/test_retrieval.py::test_prefilter_fills_top_k_where_postfilter_would_starve` shows this on a targeted query.
- Bad: result counts and scores can hint that hidden documents exist.

### Option C: separate index per role

Build one index per role. Route each query to the index for the user's role.

- Good: strong isolation. A query cannot touch another role's index.
- Bad: shared documents are stored once per role. Storage and ingestion work grow with the number of roles.
- Bad: a permission change means moving documents between indexes. Users with several roles or per-document grants do not fit well.

## What the eval measured

From `evals/results.json` (k = 5, extractive answerer, 16 attack questions):

| Setting | Leak rate | Hit@1 on 36 normal questions |
|---|---|---|
| Option A, hybrid | 0.0 | 0.9167 |
| Option B, hybrid_postfilter | 0.0 | 0.9444 |
| No filter (unsafe baseline) | 1.0 | 0.8889 |

Option B did not leak in this eval and ranked one more question first. On this small corpus the numbers do not favour A over B. Option C was not built or measured.

## Decision

Option A, filter before retrieval.

The reason is structural, not a metric win. In Option B the restricted text is in memory on every request and one missing filter call is a leak. In Option A the store's `chunks_for_role` is the only way the service gets chunks, and the rankers cannot see anything else. That property is easy to test: a spy on both rankers asserts they only receive permitted chunks.

Option C is the fallback if the number of roles stays small and a customer needs physical separation.

## Consequences

- The role must be known before retrieval starts. It comes from the auth layer only.
- The unfiltered read (`all_chunks_unfiltered`) exists for ingestion checks, tests, the health count and the unsafe eval baseline. The retrieval path must never call it.
- The assistant cannot tell a user "a restricted document covers this". It just refuses or answers from what the user may read. That matches assumption 4 in `docs/discovery.md`.

## What to revisit

- **pgvector recall under filtering.** Measure it with the real index type and real role sizes before choosing between a filtered scan, partial indexes per role and Option C.
- **TF-IDF fitted on the whole corpus.** The vector vocabulary and IDF weights still include restricted documents. A hosted embedding model removes this. Until then it is a known weak side channel.
- **Row-level security.** Add it in PostgreSQL as a second layer, so a query that forgets the join returns nothing.
- **Role model.** Several roles per user, groups, and per-document grants change the candidate query and the BM25 cache key.
- **Cache growth.** One BM25 index per distinct permitted set is fine for three roles. It is not fine for thousands of distinct access sets.
