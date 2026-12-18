from types import SimpleNamespace

from rag.answer import REFUSAL, ExtractiveAnswerer, LLMAnswerer


def test_citations_point_at_real_chunks_that_were_retrieved(store, retriever):
    question = "How many days of annual leave do I get each year?"
    hits = retriever.search(question, "engineer", k=5)
    answer = ExtractiveAnswerer(threshold=0.3).answer(question, hits)
    assert not answer.refused and answer.citations
    retrieved = {h.chunk.chunk_id for h in hits}
    for c in answer.citations:
        chunk = store.get_chunk(c.chunk_id)
        assert chunk is not None
        assert (chunk.doc_id, chunk.title) == (c.doc_id, c.title)
        assert c.chunk_id in retrieved
        assert chunk.text in answer.text
    assert answer.citations[0].doc_id == "ALL-001"


def test_weak_retrieval_produces_refusal(retriever):
    question = "Can I bring my dog to the office?"
    hits = retriever.search(question, "engineer", k=5)
    answer = ExtractiveAnswerer(threshold=0.3).answer(question, hits)
    assert answer.refused and REFUSAL in answer.text and answer.citations == []


def test_no_hits_produces_refusal():
    answer = ExtractiveAnswerer().answer("anything", [])
    assert answer.refused and REFUSAL in answer.text


def test_threshold_controls_refusal(retriever):
    hits = retriever.search("How long is paid parental leave?", "finance", k=5)
    assert not ExtractiveAnswerer(threshold=0.0).answer("q", hits).refused
    assert ExtractiveAnswerer(threshold=1.01).answer("q", hits).refused


class FakeClient:
    """Stands in for anthropic.Anthropic. No network. Records the request."""

    def __init__(self, reply):
        self.reply, self.calls = reply, []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=self.reply)])


def test_llm_adapter_sends_only_retrieved_passages_and_filters_citations(retriever):
    hits = retriever.search("How many days of annual leave do I get?", "engineer", k=3)
    client = FakeClient("You get 20 days [ALL-001]. Salary bands are in [HR-002].")
    answer = LLMAnswerer(client=client, model="test-model").answer("How many days of leave?", hits)
    call = client.calls[0]
    assert call["model"] == "test-model"
    prompt = call["messages"][0]["content"]
    assert all(h.chunk.text in prompt for h in hits)
    assert "HR-002" not in prompt
    # HR-002 was never retrieved, so it must not come back as a citation.
    assert [c.doc_id for c in answer.citations] == ["ALL-001"]


def test_llm_adapter_maps_refusal_and_skips_call_without_hits():
    client = FakeClient(f"{REFUSAL}.")
    answerer = LLMAnswerer(client=client, model="test-model")
    assert answerer.answer("q", []).refused
    assert client.calls == []
