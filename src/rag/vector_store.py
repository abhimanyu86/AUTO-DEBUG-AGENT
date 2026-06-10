"""Builds and queries the FAISS index over the bug-pattern knowledge base."""
from __future__ import annotations

import pathlib

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langsmith import traceable

from src.llm_factory import get_embeddings, load_config
from src.rag.knowledge_base import BUG_PATTERNS, pattern_to_document


def _index_path() -> pathlib.Path:
    return pathlib.Path(load_config()["rag"]["index_path"])


def build_index() -> FAISS:
    """Embed every bug pattern and persist a FAISS index to disk."""
    docs = [
        Document(page_content=pattern_to_document(p), metadata={"id": p["id"]})
        for p in BUG_PATTERNS
    ]
    store = FAISS.from_documents(docs, get_embeddings())
    store.save_local(str(_index_path()))
    return store


def load_index() -> FAISS:
    """Load the index, building it the first time if it doesn't exist yet."""
    path = _index_path()
    if path.exists():
        return FAISS.load_local(
            str(path), get_embeddings(), allow_dangerous_deserialization=True
        )
    return build_index()


@traceable(run_type="retriever", name="RAG: retrieve bug patterns")
def retrieve_patterns(query: str, k: int | None = None) -> str:
    """Return the top-k bug patterns most similar to the query code, as one string."""
    k = k or load_config()["rag"]["top_k"]
    store = load_index()
    hits = store.similarity_search(query, k=k)
    if not hits:
        return "No matching patterns found."
    return "\n\n---\n\n".join(h.page_content for h in hits)


if __name__ == "__main__":
    # Run `python -m src.rag.vector_store` once to pre-build the index.
    build_index()
    print(f"Index built at {_index_path()}")
