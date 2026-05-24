"""Query → top-k chunks with audio offsets."""
from __future__ import annotations
import numpy as np
import pandas as pd

from .index import load
from .embed import embed_query


def search(query: str, k: int = 5) -> list[dict]:
    idx, meta = load()
    if idx is None or meta.empty:
        return []
    q = embed_query(query).reshape(1, -1)
    k = min(k, idx.ntotal)
    scores, ids = idx.search(q, k)
    out = []
    for score, i in zip(scores[0], ids[0]):
        if i < 0:
            continue
        row = meta.iloc[int(i)]
        out.append({
            "score": float(score),
            "audio_id": row["audio_id"],
            "chunk_id": row["chunk_id"],
            "text": row["text"],
            "start": float(row["start"]),
            "end": float(row["end"]),
            "audio_path": row["audio_path"],
        })
    return out
