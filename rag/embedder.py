"""
rag/embedder.py — Sentence-Transformers embeddings wrapper
"""

from sentence_transformers import SentenceTransformer
from typing import List
import numpy as np

_model: SentenceTransformer | None = None
MODEL_NAME = "all-MiniLM-L6-v2"


def get_model() -> SentenceTransformer:
    """Lazy-load the embedding model (cached after first call)."""
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed(text: str) -> List[float]:
    """Embed a single text string."""
    return get_model().encode(text, normalize_embeddings=True).tolist()


def embed_batch(texts: List[str], batch_size: int = 64) -> List[List[float]]:
    """Embed a list of texts in batches."""
    model = get_model()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > 50,
    )
    return embeddings.tolist()
