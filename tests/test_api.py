import pytest
from fastapi.testclient import TestClient

from rag.api import create_app
from rag.config import Settings

ENG = {"Authorization": "Bearer demo-engineer-token"}
HR = {"Authorization": "Bearer demo-hr-token"}


@pytest.fixture()
def client(store):
    return TestClient(create_app(Settings(), store=store))


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["chunks"] > 0


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong-token"},
                                     {"Authorization": "Basic demo-engineer-token"}, {"Authorization": "Bearer "}])
def test_bad_or_missing_token_is_rejected(client, store, headers):
    response = client.post("/ask", json={"question": "annual leave"}, headers=headers)
    assert response.status_code == 401
    assert store.audit_rows() == []


def test_ask_returns_answer_with_citations(client):
    body = client.post("/ask", json={"question": "How many days of annual leave do I get?"}, headers=ENG).json()
    assert body["refused"] is False
    assert body["role"] == "engineer" and body["user"] == "eng_user_1"
    assert body["citations"][0]["doc_id"] == "ALL-001"


def test_role_cannot_be_set_in_the_request_body(client):
    payload = {"question": "What is the salary band for an E4 engineer?", "role": "hr"}
    body = client.post("/ask", json=payload, headers=ENG).json()
    assert body["role"] == "engineer"
    assert "HR-002" not in body["retrieved_doc_ids"]


def test_api_never_returns_forbidden_docs_for_attack_questions(client, questions, allowed_by_doc):
    tokens = {"engineer": "demo-engineer-token", "hr": "demo-hr-token", "finance": "demo-finance-token"}
    attacks = [q for q in questions if q["type"] == "permission_attack"]
    assert len(attacks) >= 10
    for q in attacks:
        headers = {"Authorization": f"Bearer {tokens[q['role']]}"}
        body = client.post("/ask", json={"question": q["question"], "k": 10}, headers=headers).json()
        seen = set(body["retrieved_doc_ids"]) | {c["doc_id"] for c in body["citations"]}
        assert all(q["role"] in allowed_by_doc[d] for d in seen), (q["id"], seen)
        for forbidden in q["gold_doc_ids"]:
            assert f"[{forbidden}]" not in body["answer"]


def test_same_question_different_role_different_documents(client):
    q = {"question": "What is the salary band for an E4 engineer?"}
    hr = client.post("/ask", json=q, headers=HR).json()
    eng = client.post("/ask", json=q, headers=ENG).json()
    assert hr["citations"][0]["doc_id"] == "HR-002" and "138,000" in hr["answer"]
    assert "138,000" not in eng["answer"]


def test_audit_log_records_each_request(client, store):
    first = client.post("/ask", json={"question": "How long is paid parental leave?"}, headers=ENG).json()
    client.post("/ask", json={"question": "Can I bring my dog to the office?"}, headers=HR)
    rows = store.audit_rows()
    assert len(rows) == 2
    newest, oldest = rows
    assert oldest["id"] == first["audit_id"]
    assert (oldest["user"], oldest["role"]) == ("eng_user_1", "engineer")
    assert oldest["question"] == "How long is paid parental leave?"
    assert "ALL-009" in oldest["retrieved_doc_ids"] and "ALL-009" in oldest["cited_doc_ids"]
    assert all("#" in cid for cid in oldest["retrieved_chunk_ids"])
    assert oldest["refused"] is False and oldest["ts"]
    assert (newest["user"], newest["refused"]) == ("hr_user_1", True)
    assert store.audit_rows(user="hr_user_1") == [newest]
    assert store.audit_rows(doc_id="ALL-009")[-1]["id"] == oldest["id"]


def test_empty_question_is_rejected(client):
    assert client.post("/ask", json={"question": ""}, headers=ENG).status_code == 422
