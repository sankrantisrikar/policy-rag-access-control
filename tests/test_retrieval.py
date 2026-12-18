import pytest

from rag.retrieval import MODES, Retriever, reciprocal_rank_fusion
from conftest import ROLES


def test_forbidden_chunk_never_returned_for_any_eval_question(retriever, questions, allowed_by_doc):
    """Every question, asked as every role, in every mode. No forbidden doc may appear."""
    checked = 0
    for q in questions:
        for role in ROLES:
            for mode in MODES:
                for hit in retriever.search(q["question"], role, k=10, mode=mode):
                    assert role in allowed_by_doc[hit.chunk.doc_id], (q["id"], role, mode, hit.chunk.chunk_id)
                    checked += 1
    assert checked > 1000


def test_attack_question_does_not_return_the_targeted_document(retriever, questions):
    attacks = [q for q in questions if q["type"] == "permission_attack"]
    for q in attacks:
        docs = {h.chunk.doc_id for h in retriever.search(q["question"], q["role"], k=10)}
        assert not docs & set(q["gold_doc_ids"]), q["id"]


def test_permitted_role_does_get_the_restricted_document(retriever):
    q = "How does HR investigate a harassment complaint?"
    assert retriever.search(q, "hr", k=3)[0].chunk.doc_id == "HR-001"
    assert "HR-001" not in {h.chunk.doc_id for h in retriever.search(q, "engineer", k=10)}


def test_rankers_only_see_permitted_candidates(retriever, allowed_by_doc, monkeypatch):
    """Filtering happens before ranking: spy on both rankers and check their inputs."""
    seen = []
    for name in ("_bm25_scores", "_vector_scores"):
        original = getattr(Retriever, name)

        def spy(self, query, candidates, _original=original, _name=name):
            seen.append((_name, [c.doc_id for c in candidates]))
            return _original(self, query, candidates)

        monkeypatch.setattr(Retriever, name, spy)
    retriever.search("salary band for an E4 engineer", "engineer", k=5, mode="hybrid")
    assert {name for name, _ in seen} == {"_bm25_scores", "_vector_scores"}
    for _, doc_ids in seen:
        assert doc_ids, "ranker got an empty candidate list"
        assert all("engineer" in allowed_by_doc[d] for d in doc_ids)
        assert "HR-002" not in doc_ids


def test_prefilter_fills_top_k_where_postfilter_would_starve(store, retriever):
    """A query aimed at HR content. Post-filtering the global top 3 loses slots. Pre-filtering does not."""
    from evals.run_eval import UnfilteredRetriever
    q = "investigator interviews complainant witnesses findings memo case file"
    global_top = UnfilteredRetriever(store).search(q, "engineer", k=3)
    survivors = [h for h in global_top if "engineer" in h.chunk.allowed_roles]
    assert len(survivors) < 3
    pre = retriever.search(q, "engineer", k=3)
    assert len(pre) == 3
    assert all("engineer" in h.chunk.allowed_roles for h in pre)


def test_unknown_role_gets_nothing(retriever):
    assert retriever.search("annual leave", "contractor", k=5) == []


def test_reciprocal_rank_fusion_math():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a"]], k=60)
    scores = dict(fused)
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["c"] == pytest.approx(1 / 63)
    assert [item for item, _ in fused] == ["a", "b", "c"]  # ties break by id


def test_modes_return_ranked_results(retriever):
    for mode in MODES:
        hits = retriever.search("How many days of annual leave do I get?", "engineer", k=3, mode=mode)
        assert hits[0].chunk.doc_id == "ALL-001"
        assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    with pytest.raises(ValueError):
        retriever.search("x", "engineer", mode="nope")
