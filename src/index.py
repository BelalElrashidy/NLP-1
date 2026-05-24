"""FAISS index build/load + metadata sidecar."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import faiss

from .config import INDEX_PATH, META_PATH
from .embed import embed_passages, dim


def _empty_meta() -> pd.DataFrame:
    return pd.DataFrame(columns=[
        "audio_id", "chunk_id", "text", "start", "end", "audio_path"
    ])


def load() -> tuple[faiss.Index | None, pd.DataFrame]:
    if INDEX_PATH.exists() and META_PATH.exists():
        idx = faiss.read_index(str(INDEX_PATH))
        meta = pd.read_parquet(META_PATH)
        return idx, meta
    return None, _empty_meta()


def save(idx: faiss.Index, meta: pd.DataFrame) -> None:
    faiss.write_index(idx, str(INDEX_PATH))
    meta.to_parquet(META_PATH, index=False)


def add_chunks(chunks: list[dict], audio_path: str) -> None:
    """Embed + append. Skips chunks already indexed (by chunk_id)."""
    if not chunks:
        return
    idx, meta = load()
    existing = set(meta["chunk_id"].tolist()) if not meta.empty else set()
    new = [c for c in chunks if c["chunk_id"] not in existing]
    if not new:
        return

    vecs = embed_passages([c["text"] for c in new])
    if idx is None:
        idx = faiss.IndexFlatIP(dim())
    idx.add(vecs)

    rows = pd.DataFrame([{
        **c,
        "audio_path": audio_path,
    } for c in new])
    meta = pd.concat([meta, rows], ignore_index=True)
    save(idx, meta)


def reset() -> None:
    if INDEX_PATH.exists():
        INDEX_PATH.unlink()
    if META_PATH.exists():
        META_PATH.unlink()
