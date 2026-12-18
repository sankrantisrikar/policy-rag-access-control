# Discovery notes

**This is a synthetic scenario.** There is no real customer. No interviews took place. The company, the users and the workflow below are invented to give the project a realistic shape. Nothing here is a finding from real people.

## Who the user is (assumed)

Harlow Ridge Logistics is an invented mid-size logistics software company. Three groups would use the assistant:

- **Engineers.** They ask about leave, expenses, on-call, deploys and production access.
- **People Team (HR) partners.** They ask the same general questions, plus questions about investigations, improvement plans and salary bands.
- **Finance analysts.** They ask about approvals, close procedures, audits and payroll.

The buyer in this scenario is the Head of People. The blocker is the security lead, who will not approve a shared assistant if HR case procedures can surface for other staff.

## What they do today (assumed)

- Policies live as documents in several shared folders with folder-level permissions.
- Staff search by keyword or ask in chat. HR and Finance answer the same questions many times.
- Restricted procedures sit in separate folders. People without access do not know what exists, which is intended.
- An earlier idea of "one chatbot over all folders" was rejected, because it would index restricted folders with a service account that can read everything.

## The problem to solve

Give one assistant to everyone, without widening anyone's access. The assistant must respect the same boundaries as the folders. It must also be able to say "I don't have enough information" instead of guessing.

## Success metrics

These are the metrics the project measures. Targets are proposals for a first pilot, not results.

| Metric | How it is measured | Proposed pilot target |
|---|---|---|
| Leak rate | `evals/run_eval.py`, attack questions | 0. Any leak blocks release. |
| Retrieval hit rate at 5 | `evals/run_eval.py`, normal questions | Agree with the customer after a baseline on real questions |
| Correct refusal rate | `evals/run_eval.py`, unanswerable questions | Agree after a baseline |
| Audit coverage | Every /ask call has an audit row | 100 percent |

Measured values for the synthetic corpus are in the README. Business metrics such as time saved or fewer repeated questions are **not measured** here. They would need a real pilot.

## Assumptions

1. Each document has one list of allowed roles. Permissions are per document, not per paragraph.
2. A user has exactly one role, supplied by the identity system.
3. Three roles are enough for a first version: engineer, hr, finance.
4. The existence of a restricted document is itself sensitive. The assistant should not say "that exists but you cannot see it".
5. Documents are short text policies in English. No scans, tables or spreadsheets.
6. Document permissions in the source system are correct. The assistant copies them. It does not fix them.
7. A wrong refusal is cheaper than a wrong answer. A leak is far more costly than either.

## Questions to ask a real customer first

- Where is the source of truth for document permissions, and how often does it change?
- Do users hold several roles at once? Are there per-person exceptions?
- Who reviews the audit log, and how long must it be kept?
- May restricted text be sent to a hosted LLM at all?
- What should the assistant say when a restricted document would have answered the question?
