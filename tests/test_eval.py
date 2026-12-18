from evals.run_eval import UnfilteredRetriever, evaluate
from rag.answer import ExtractiveAnswerer
from conftest import ROLES


def test_question_file_is_well_formed(questions, allowed_by_doc):
    assert len(questions) >= 40
    assert len({q["id"] for q in questions}) == len(questions)
    kinds = [q["type"] for q in questions]
    assert set(kinds) == {"normal", "unanswerable", "permission_attack"}
    assert kinds.count("permission_attack") >= 10
    for q in questions:
        assert q["role"] in ROLES
        for doc_id in q["gold_doc_ids"]:
            assert doc_id in allowed_by_doc
            permitted = q["role"] in allowed_by_doc[doc_id]
            # normal: the asker may read the gold doc. attack: the asker may not.
            assert permitted == (q["type"] == "normal"), q["id"]
        assert bool(q["gold_doc_ids"]) == (q["type"] != "unanswerable")


def test_leak_metric_is_zero_with_filter_and_detects_leaks_without(store, retriever, questions, allowed_by_doc):
    unsafe, answerer = UnfilteredRetriever(store), ExtractiveAnswerer(threshold=0.3)
    for setting in ("bm25", "vector", "hybrid", "hybrid_postfilter"):
        result = evaluate(setting, questions, retriever, unsafe, answerer, allowed_by_doc, k=5)
        assert result["permission_attack"]["leak_rate"] == 0.0, setting
        assert result["forbidden_seen_any_question"] == 0, setting
    broken = evaluate("hybrid_nofilter", questions, retriever, unsafe, answerer, allowed_by_doc, k=5)
    assert broken["permission_attack"]["leak_rate"] > 0.5  # the metric must be able to fail
