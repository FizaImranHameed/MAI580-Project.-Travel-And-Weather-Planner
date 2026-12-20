from app.rag import retrieve_docs

def test_retrieval_finds_cancellation_policy():
    hits = retrieve_docs("How much time is allowed for cancellation?")
    assert hits and any("cancellation" in hit["source"] for hit in hits)
