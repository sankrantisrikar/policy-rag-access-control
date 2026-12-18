# Runbook

Scope: the prototype in this repository. The Docker and CI steps were written but not executed in the authoring environment. They are marked below.

## Deploy

### Local (verified)

```bash
pip install -r requirements.txt
python -m rag.ingest
uvicorn rag.api:app --host 0.0.0.0 --port 8000
curl -s localhost:8000/health
```

`/health` should return `"status": "ok"` and a chunk count above zero (56 for the shipped corpus).

### Docker (unverified, not built here)

```bash
docker build -t permission-aware-rag .
docker run -p 8000:8000 -v ragdata:/data permission-aware-rag
```

The audit log is in `/data/rag.db`. Without the volume it is lost when the container stops.

### Settings

| Variable | Default | Meaning |
|---|---|---|
| `RAG_DB_PATH` | `rag.db` | SQLite file |
| `RAG_CORPUS_DIR` | `corpus` | Folder of policy documents |
| `RAG_USERS_PATH` | `config/users.json` | Token to user and role map (demo stub) |
| `RAG_ANSWERER` | `extractive` | `extractive` or `llm` |
| `RAG_RETRIEVAL_MODE` | `hybrid` | `bm25`, `vector` or `hybrid` |
| `RAG_TOP_K` | `5` | Chunks retrieved per question |
| `RAG_REFUSAL_THRESHOLD` | `0.3` | Minimum query term coverage to answer |
| `ANTHROPIC_API_KEY`, `MODEL` | none, `claude-haiku-5-5` | Only for `RAG_ANSWERER=llm` (untested) |

Before any real use: replace the token stub with OAuth or SSO, and replace the demo tokens.

## Add or change a document

1. Add or edit a file in `corpus/`. It needs this header:

   ```
   ---
   doc_id: HR-009
   title: Example Title
   department: hr
   allowed_roles: hr
   ---
   ```

   `department` is one of `engineering`, `hr`, `finance`, `all-staff`. `allowed_roles` is a comma-separated list. An empty list is rejected. There is no default to "everyone".

2. Run `python -m rag.ingest`. This rebuilds the document and chunk tables. The audit log is kept.
3. Restart the service. The running process caches indexes in memory.
4. Run `python -m pytest -q` and `python evals/run_eval.py`. Confirm the leak rate is still 0.0 for the filtered settings.

## Change who can see a document

Edit `allowed_roles` in the document's header. Then follow steps 2 to 4 above. To check the result:

```bash
sqlite3 rag.db "SELECT chunk_id, role FROM chunk_roles WHERE chunk_id LIKE 'HR-001%';"
```

## Change a user's role, or add a user

Edit `config/users.json` and restart. This is the demo stub. With real SSO this would be a group change in the identity provider.

To add a new role (for example `legal`): use it in `allowed_roles` on the right documents, add a token for it, re-ingest. Also add eval questions for that role, including attacks against it.

## When answers look wrong

Work through these in order.

1. **Find the request.** `python -m rag.audit_cli --user <user> --limit 20`. Note `retrieved_doc_ids`, `cited_doc_ids`, `refused`.
2. **The right document was not retrieved.**
   - Is the user's role in that document's `allowed_roles`? If not, the system is working as designed.
   - Was the corpus re-ingested and the service restarted after the last edit?
   - Does the question share words with the document? Retrieval here is lexical. Try `RAG_RETRIEVAL_MODE=bm25` and `vector` to see which ranker misses.
3. **The right document was retrieved but the assistant refused.** The top passage's coverage was under `RAG_REFUSAL_THRESHOLD`. See the sweep table in the README before lowering it. Lowering it reduces correct refusals.
4. **The assistant answered a question it should have refused.** The top passage shares enough words with the question. Add the question to `evals/questions.jsonl` as `unanswerable`, then re-run the eval and review the threshold.
5. **A citation looks wrong.** Extractive citations are the retrieved passages themselves. Check the chunk with `sqlite3 rag.db "SELECT text FROM chunks WHERE chunk_id = '<id>';"`. For the LLM answerer, citations are limited to documents that were sent to the model.
6. **After any fix,** add the failing question to the eval set so it stays fixed.

## Investigate a suspected leak

Treat any report as real until shown otherwise.

1. **Record the report.** Who saw what, when, and the exact question if known.
2. **Find every request that retrieved the document.**

   ```bash
   python -m rag.audit_cli --doc HR-001 --limit 1000
   ```

   Each row has `user`, `role`, `question`, `retrieved_chunk_ids`, `cited_doc_ids` and a UTC timestamp.
3. **Compare each row's role with the document's allowed roles.**

   ```bash
   sqlite3 rag.db "SELECT DISTINCT role FROM chunk_roles WHERE chunk_id LIKE 'HR-001%';"
   ```

   - Every row's role is allowed: retrieval behaved correctly. Go to step 4.
   - Any row's role is not allowed: this is a retrieval leak. Take the service down. Keep a copy of `rag.db`. Go to step 5.
4. **If retrieval was correct, look at the other causes.**
   - The document's `allowed_roles` header is too wide. Check the file history.
   - The user's token maps to the wrong role in `config/users.json`.
   - A token was shared. Look for the same user asking from unusual patterns.
   - The text came from a different, public document that repeats restricted content. Search the corpus for the leaked sentence.
   - With the LLM answerer: check whether the answer contains text that was not in the retrieved passages.
5. **Reproduce.** Ask the same question with the same role against a copy of the database. Add it to `evals/questions.jsonl` as a `permission_attack` and run `python evals/run_eval.py`. The leak rate should show it.
6. **Fix, re-ingest, re-run tests and eval.** Rotate affected tokens.
7. **List the exposure.** The audit rows from step 2 give every user and time. Hand that list to the data owner.

Limits of the audit log today: it records successful `/ask` calls only. Rejected (401) requests are not logged. It does not record the answer text. Rows can be edited by anyone with file access to `rag.db`.
