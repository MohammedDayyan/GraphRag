"""
rag/vector_store.py — ChromaDB persistent vector store for startup funding events
"""

import chromadb
from chromadb.config import Settings
from pathlib import Path
from typing import List, Dict, Any
from rag.embedder import embed, embed_batch

CHROMA_DIR = Path(__file__).parent.parent / "chroma_db"
COLLECTION_NAME = "startup_knowledge"

_client = None
_collection = None


def get_collection():
    """Return (or create) the ChromaDB collection."""
    global _client, _collection
    if _collection is None:
        CHROMA_DIR.mkdir(exist_ok=True)
        _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = _client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def upsert_documents(
    ids: List[str],
    documents: List[str],
    metadatas: List[Dict[str, Any]],
) -> None:
    """Embed and upsert documents into ChromaDB."""
    collection = get_collection()
    embeddings = embed_batch(documents)
    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )


def query(question: str, n_results: int = 5) -> List[Dict[str, Any]]:
    """
    Semantic search: embed the question and return top-N similar documents.
    Returns a list of dicts with: document, metadata, distance.
    """
    collection = get_collection()
    if collection.count() == 0:
        return []

    q_embedding = embed(question)
    results = collection.query(
        query_embeddings=[q_embedding],
        n_results=min(n_results, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    output = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        output.append({
            "document": doc,
            "metadata": meta,
            "similarity": round(1 - dist, 4),  # cosine distance → similarity
        })
    return output


def get_collection_size() -> int:
    return get_collection().count()


def clear_collection() -> None:
    collection = get_collection()
    all_ids = collection.get()["ids"]
    if all_ids:
        collection.delete(ids=all_ids)
