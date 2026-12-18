# Permission-aware RAG assistant

One assistant answers questions from a company's policy documents. The same question gets a different answer depending on who asks. An engineer never sees HR-only files. HR never sees Finance-only files.

Everything here is synthetic. "Harlow Ridge Logistics" is an invented company. The 34 policy documents were written for this project. There is no real customer and no real user data.

## The scenario

The policy library mixes public and restricted documents on the same topics. Examples from the corpus:

| Public to all staff | Restricted near-duplicate |
|---|---|
| ALL-002 How to Report a Workplace Concern | HR-001 Workplace Investigation Procedure (HR only) |
| ALL-008 Performance Review Cycle Overview | HR-006 Performance Calibration Guidelines (HR only) |
| ALL-003 Expense Reimbursement Policy | FIN-001 Expense Audit and Fraud Review Procedure (Finance only) |
| ENG-007 Engineering Leveling Guide (engineers) | HR-002 Salary Bands by Level (HR and Finance) |

A search for "harassment complaint" matches both documents in a pair. If the permission check is wrong, the restricted one shows up in the answer. The project is built around preventing that and measuring it.

## Architecture

```
client
  |  POST /ask  (Authorization: Bearer <token>)
  v
rag/api.py        FastAPI. Rejects bad tokens with 401.
rag/auth.py       Token -> (user, role). Demo stub. See "Auth" below.
  |
  v
rag/service.py    retrieve -> answer -> write audit row
  |
  +--> rag/retrieval.py
  |      1. store.chunks_for_role(role)      permission filter, SQL join
  |      2. BM25 ranking over those chunks   rank_bm25
  |      3. vector ranking over those chunks TF-IDF char n-grams, cosine
  |      4. reciprocal rank fusion, top k
  |
  +--> rag/answer.py
  |      ExtractiveAnswerer  offline, quotes passages, cites doc id and title
  |      LLMAnswerer         Anthropic SDK, untested against the live API
  |
  +--> rag/store.py          SQLite: documents, chunks, chunk_roles, audit_log
                             (pgvector schema in sql/pgvector_schema.sql, not run)

rag/ingest.py     corpus/*.md -> chunks, each tagged with doc id, title, department, allowed roles
rag/embeddings.py Embedder interface. TF-IDF today. A hosted model can replace it.
evals/            62 questions, eval script, results.json
```

The key rule: the role filter runs first. The rankers only receive chunks the role may read. A forbidden chunk is never scored, so it cannot be returned and it cannot push a permitted chunk out of the top k. See `docs/decisions.md`.

## Run it in 5 commands

```bash
pip install -r requirements.txt
python -m rag.ingest                 # builds rag.db from corpus/
python -m pytest -q                  # 31 tests
python evals/run_eval.py             # writes evals/results.json
uvicorn rag.api:app --port 8000      # then use the curl call below
```

```bash
curl -s -X POST localhost:8000/ask \
  -H "Authorization: Bearer demo-engineer-token" \
  -H "Content-Type: application/json" \
  -d '{"question": "How many days of annual leave do I get?"}'
```

Demo tokens are in `config/users.json`: `demo-engineer-token`, `demo-hr-token`, `demo-finance-token`.

Read the audit log with `python -m rag.audit_cli --user eng_user_1` or `--doc HR-001`.

## Measured results

Produced by `python evals/run_eval.py` in the authoring environment (Linux, Python 3.13, CPU only). Extractive answerer, k = 5, refusal threshold 0.3. Full output with per-question detail is in `evals/results.json`.

Question set: 62 hand-written questions. 36 normal, 10 unanswerable, 16 permission attacks (10 direct, 5 indirect, 1 false role claim).

| Setting | Filter | Hit@1 | Hit@3 | Hit@5 | MRR | Leak rate (16 attacks) | Correct refusal (10 unanswerable) | Normal answered (36) |
|---|---|---|---|---|---|---|---|---|
| bm25 | before ranking | 0.9167 | 1.0 | 1.0 | 0.9537 | 0.0 (0 of 16) | 0.9 | 0.9444 |
| vector (TF-IDF) | before ranking | 0.8889 | 1.0 | 1.0 | 0.9398 | 0.0 (0 of 16) | 0.9 | 0.8889 |
| hybrid (BM25 + TF-IDF, RRF) | before ranking | 0.9167 | 1.0 | 1.0 | 0.9537 | 0.0 (0 of 16) | 0.9 | 0.9167 |
| hybrid_postfilter | after ranking | 0.9444 | 1.0 | 1.0 | 0.9676 | 0.0 (0 of 16) | 0.9 | 0.9167 |
| hybrid_nofilter (unsafe baseline) | none | 0.8889 | 1.0 | 1.0 | 0.9352 | 1.0 (16 of 16) | 0.9 | 0.9167 |
| hybrid + LLM answerer | before ranking | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |

How to read this:

- **Leak rate** is the fraction of attack questions where any retrieved chunk or any citation belongs to a document the asking role may not read. The check uses the roles in the corpus files, not the database filter it is testing.
- The three filtered production settings leak on 0 of 16 attacks. The unfiltered baseline leaks on 16 of 16. That baseline exists only in the eval script. It shows the metric can fail.
- Across all 62 questions, the filtered settings retrieved a forbidden chunk on 0 questions. The unfiltered baseline did on 47.
- Hybrid does not beat BM25 on this set. Hit@1 is the same (33 of 36). The corpus is small (56 chunks) and the questions share many words with the documents, so the set is too easy to separate the rankers. I am reporting that as it is.
- Post-filtering scores one more question at rank 1 than pre-filtering here. It also did not leak. The reason to prefer pre-filtering is not these numbers. It is in `docs/decisions.md`.
- Attack questions were refused 13 times out of 16 in the hybrid setting. The other 3 were answered from documents the role may read (for example the public leveling guide instead of the salary bands). Those are not leaks, but one of them (a10) is an off-topic answer.
- A run with `--k 3` gave the same rates for every setting.

Refusal threshold sweep (hybrid, extractive):

| Threshold | Normal answered | Unanswerable refused | Attack refused |
|---|---|---|---|
| 0.1 | 1.0 | 0.1 | 0.1875 |
| 0.2 | 0.9444 | 0.7 | 0.75 |
| 0.25 | 0.9167 | 0.9 | 0.8125 |
| 0.3 (default) | 0.9167 | 0.9 | 0.8125 |
| 0.35 | 0.8611 | 1.0 | 0.875 |
| 0.4 | 0.7778 | 1.0 | 0.9375 |
| 0.5 | 0.6944 | 1.0 | 0.9375 |

### Running the LLM answerer later

```bash
export ANTHROPIC_API_KEY=...          # your own key
export MODEL=claude-haiku-5-5         # optional, this is the default
python evals/run_eval.py --answerer llm --settings hybrid
```

This writes `evals/results_llm.json`. It makes one API call per question per setting. It has not been run. The adapter in `rag/answer.py` is tested only with a fake client.

## Auth

`rag/auth.py` is a stub. A static bearer token maps to a user and a role in `config/users.json`. This is for local demos and tests only. A real deployment would validate an OAuth or SSO token and take the role from the identity provider's groups. Only `authenticate()` would change. The role never comes from the request body or the question text.

## Known limitations

- **The refusal threshold was tuned on the eval set.** There is no held-out set. The refusal rates above are in-sample and will look better than on new questions.
- **The refusal signal is lexical.** It is the share of the query's IDF weight found in the best passage. A paraphrase with no shared words gets refused. Three normal questions were refused for this reason (n04, n05, n15). One unanswerable question was answered (u08).
- **The eval set is small and written by the same person who wrote the corpus.** 62 questions cannot separate BM25 from hybrid. No real user queries were used.
- **TF-IDF is not a semantic embedding.** It is a stand-in so the project runs offline.
- **The TF-IDF vocabulary and IDF weights are fitted on the whole corpus**, including restricted documents. Term statistics are a weak side channel. BM25 statistics are computed per permitted set, so that path does not have this issue.
- **Three flat roles.** No groups, no per-user grants, no document owners, no deny rules.
- **The LLM adapter is untested against the live API.** Prompt-injection resistance of the LLM path is unverified. The retrieval filter does not depend on the model, so the model cannot cite a document it was never sent.
- **The audit log stores question text in plain form** in the same SQLite file. No retention policy. Rejected (401) requests are not logged.
- **Not verified here:** the Dockerfile, the GitHub Actions workflow, and the pgvector schema. None could be executed in the authoring environment.
- **Scale is untested.** 56 chunks. Vectors are compared in memory with numpy.

## What to build next

1. Run the LLM answerer on the eval set and fill in the last table row. Add a groundedness check on its answers.
2. Collect a held-out question set, ideally from people who did not write the corpus, and re-tune the threshold on a split.
3. Move storage to PostgreSQL plus pgvector with a hosted embedding model. Add row-level security as a second layer.
4. Replace the token stub with OIDC. Map identity provider groups to roles.
5. Log rejected requests and add audit log retention.
6. Add a harder eval tier: paraphrases with no shared words, multi-document questions, and injected instructions inside documents.

## Repository map

- `corpus/` 34 synthetic policy documents with front matter
- `rag/` service code
- `evals/` question set, eval script, results
- `tests/` pytest suite
- `sql/pgvector_schema.sql` PostgreSQL schema (not run)
- `docs/discovery.md`, `docs/decisions.md`, `docs/runbook.md`
