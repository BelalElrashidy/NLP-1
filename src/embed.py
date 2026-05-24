"""Multilingual embedding wrapper (e5 or BGE-M3)."""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from sentence_transformers import SentenceTransformer

from .config import EMBED_MODEL


@lru_cache(maxsize=1)
def _model() -> SentenceTransformer:
    return SentenceTransformer(EMBED_MODEL)


def _prefix(texts: list[str], kind: str) -> list[str]:
    # e5 family expects "query: " / "passage: " prefixes
    if "e5" in EMBED_MODEL.lower():
        tag = "query: " if kind == "query" else "passage: "
        return [tag + t for t in texts]
    return texts


def embed_passages(texts: list[str], batch_size: int = 16) -> np.ndarray:
    m = _model()
    vecs = m.encode(_prefix(texts, "passage"),
                    batch_size=batch_size,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    convert_to_numpy=True)
    return vecs.astype("float32")


def embed_query(text: str) -> np.ndarray:
    m = _model()
    v = m.encode(_prefix([text], "query"),
                 normalize_embeddings=True,
                 convert_to_numpy=True)
    return v.astype("float32")[0]


def dim() -> int:
    return _model().get_sentence_embedding_dimension()
