from types import SimpleNamespace


def test_related_evidence_is_not_sent_to_reranker():
    from agents.LegalRetrieval import LegalRetrievalAgent

    calls = []

    def rerank(question, pool):
        calls.append(pool)
        return [{**item, "score": 0.8} for item in pool]

    agent = LegalRetrievalAgent.__new__(LegalRetrievalAgent)
    agent.rerank_fn = rerank
    agent.top_k = 5
    primary = [SimpleNamespace(node_id="n1", text="primary")]
    related = [{"fact": "related", "source_node": "n1"}]
    ranked, preserved, score = agent._final_rerank("q", primary, related)
    assert len(calls) == 1
    assert all(item.get("_origin") == "internal" for item in calls[0])
    assert preserved == related
    assert ranked == primary
    assert score == 0.8
