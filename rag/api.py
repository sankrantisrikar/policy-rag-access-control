"""FastAPI service. Run: uvicorn rag.api:app --port 8000"""
from __future__ import annotations

from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from .answer import Answerer, make_answerer
from .auth import AuthError, User, authenticate, load_users
from .config import Settings
from .ingest import ingest
from .retrieval import Retriever
from .service import Assistant
from .store import Store


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    k: int | None = Field(default=None, ge=1, le=10)


class CitationOut(BaseModel):
    doc_id: str
    title: str
    chunk_id: str


class AskResponse(BaseModel):
    answer: str
    refused: bool
    citations: list[CitationOut]
    retrieved_doc_ids: list[str]
    user: str
    role: str
    audit_id: int


def create_app(settings: Settings | None = None, store: Store | None = None,
               answerer: Answerer | None = None) -> FastAPI:
    settings = settings or Settings()
    if store is None:
        fresh = settings.db_path == ":memory:" or not Path(settings.db_path).exists()
        store = Store(settings.db_path)
        if fresh or store.get_meta("embedder_state") is None:
            ingest(store, settings.corpus_dir)
    users = load_users(settings.users_path)
    assistant = Assistant(store, Retriever(store),
                          answerer or make_answerer(settings.answerer, settings.refusal_threshold),
                          mode=settings.retrieval_mode, top_k=settings.top_k)

    app = FastAPI(title="Permission-aware RAG assistant")
    app.state.store = store

    def current_user(authorization: str | None = Header(default=None)) -> User:
        try:
            return authenticate(authorization, users)
        except AuthError as exc:
            raise HTTPException(status_code=401, detail=str(exc), headers={"WWW-Authenticate": "Bearer"})

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "chunks": len(store.all_chunks_unfiltered()),
                "answerer": assistant.answerer.name, "retrieval_mode": assistant.mode}

    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest, user: User = Depends(current_user)) -> AskResponse:
        result = assistant.ask(user, body.question, body.k)
        return AskResponse(
            answer=result.answer.text, refused=result.answer.refused,
            citations=[CitationOut(**c.__dict__) for c in result.answer.citations],
            retrieved_doc_ids=sorted({h.chunk.doc_id for h in result.hits}),
            user=user.user, role=user.role, audit_id=result.audit_id)

    return app


def __getattr__(name: str):  # lazy, so importing this module has no side effects
    if name == "app":
        return create_app()
    raise AttributeError(name)
