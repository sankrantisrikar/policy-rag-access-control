"""The ask pipeline: retrieve for the caller's role, answer, write the audit log."""
from __future__ import annotations

from dataclasses import dataclass

from .answer import Answer, Answerer
from .auth import User
from .retrieval import Hit, Retriever
from .store import Store


@dataclass
class AskResult:
    answer: Answer
    hits: list[Hit]
    audit_id: int


class Assistant:
    def __init__(self, store: Store, retriever: Retriever, answerer: Answerer,
                 mode: str = "hybrid", top_k: int = 5):
        self.store, self.retriever, self.answerer = store, retriever, answerer
        self.mode, self.top_k = mode, top_k

    def ask(self, user: User, question: str, k: int | None = None) -> AskResult:
        # The role comes from the authenticated user, never from the question text.
        hits = self.retriever.search(question, user.role, k=k or self.top_k, mode=self.mode)
        answer = self.answerer.answer(question, hits)
        audit_id = self.store.log_request(
            user=user.user, role=user.role, question=question,
            retrieved_chunk_ids=[h.chunk.chunk_id for h in hits],
            retrieved_doc_ids=sorted({h.chunk.doc_id for h in hits}),
            cited_doc_ids=sorted({c.doc_id for c in answer.citations}),
            refused=answer.refused, answerer=self.answerer.name)
        return AskResult(answer, hits, audit_id)
