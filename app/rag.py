"""Grounded retrieval for travel policies."""

from pathlib import Path
from langchain_core.documents import Document
from langchain_core.tools import tool


def load_chunks(folder="data/policies", size=800, overlap=150) -> list[Document]:
    docs = []
    for path in sorted(Path(folder).glob("*.md")):
        text = path.read_text(encoding="utf-8")
        if len(text) <= size:
            docs.append(Document(text, metadata={"source": path.name, "start": 0}))
            continue
        for i in range(0, len(text), max(1, size - overlap)):
            docs.append(Document(text[i:i + size], metadata={"source": path.name, "start": i}))
    return docs


def retrieve_docs(query: str, k: int = 4) -> list[dict]:
    terms = {t.lower().strip("?,.!") for t in query.split() if len(t) > 2}
    ranked = []
    for doc in load_chunks():
        text_lower = doc.page_content.lower()
        score = sum(text_lower.count(term) for term in terms)
        if score:
            ranked.append((score, doc))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [{"source": doc.metadata["source"], "text": doc.page_content}
            for _, doc in ranked[:k]]


@tool
def search_travel_policy(query: str) -> list[dict]:
    """Search the local travel and cancellation policy corpus."""
    return retrieve_docs(query)
