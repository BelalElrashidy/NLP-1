"""RAG over the gen archive (data/gen/index/chunks.index + chunks.jsonl)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import faiss
import pandas as pd

import logging
from .config import GEN_DIR, GEMINI_API_KEY, GROQ_API_KEY, GEMINI_LLM, GROQ_LLM, SUMMARIZER
from .embed import embed_query
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

_GEN_INDEX_PATH = GEN_DIR / "index" / "chunks.index"
_GEN_CHUNKS_PATH = GEN_DIR / "processed" / "chunks.jsonl"

_idx = None
_meta = None
_bm25 = None
_tokenized_corpus = None


def _load() -> tuple[faiss.Index | None, pd.DataFrame]:
    global _idx, _meta, _bm25, _tokenized_corpus
    if _idx is not None and _meta is not None:
        return _idx, _meta

    if not _GEN_INDEX_PATH.exists() or not _GEN_CHUNKS_PATH.exists():
        return None, pd.DataFrame()

    _idx = faiss.read_index(str(_GEN_INDEX_PATH))

    rows = []
    with open(_GEN_CHUNKS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    _meta = pd.DataFrame(rows)

    # Build BM25 on the fly from the same corpus
    texts = _meta["text"].fillna("").tolist()
    _tokenized_corpus = [t.lower().split() for t in texts]
    _bm25 = BM25Okapi(_tokenized_corpus)

    return _idx, _meta


def search_gen(query: str, k: int = 6, alpha: float = 0.25) -> list[dict]:
    """Hybrid dense + BM25 retrieval (alpha weights dense similarity)."""
    idx, meta = _load()
    if idx is None or meta.empty:
        return []

    # Dense retrieval
    q_emb = embed_query(query).reshape(1, -1).astype("float32")
    faiss.normalize_L2(q_emb)
    dense_scores, dense_ids = idx.search(q_emb, k)

    # BM25 retrieval
    bm25_scores = np.array(
        _bm25.get_scores(query.lower().split()), dtype=np.float32
    )
    if bm25_scores.max() > 0:
        bm25_scores = bm25_scores / bm25_scores.max()

    # Combine scores
    combined: dict[int, float] = {}
    for score, idx_val in zip(dense_scores[0], dense_ids[0]):
        if idx_val >= 0:
            combined[int(idx_val)] = float(alpha * score)

    bm25_top_k = k * 3
    for idx_val in np.argsort(bm25_scores)[-bm25_top_k:]:
        prev = combined.get(int(idx_val), 0.0)
        combined[int(idx_val)] = prev + float((1 - alpha) * bm25_scores[idx_val])

    ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)[:k]

    out = []
    for i, (idx_val, score) in enumerate(ranked):
        row = meta.iloc[idx_val]
        out.append({
            "score": float(score),
            "chunk_id": row.get("chunk_id", ""),
            "title": row.get("title", ""),
            "url": row.get("url", ""),
            "text": row.get("text", ""),
        })
    return out


RAG_PROMPT = (
    "أنت مساعد متخصص في الإجابة على الأسئلة الشرعية والدينية بناءً على المحتوى المقدم فقط.\n"
    "التعليمات:\n"
    "- أجب باللغة العربية بشكل مفصل وشامل.\n"
    "- استخدم فقط المعلومات الموجودة في السياق أدناه.\n"
    "- اذكر الأدلة والآيات والأحاديث إن وُجدت في السياق.\n"
    "- حاول الإجابة بناءً على السياق قدر الإمكان. إذا كانت المعلومات في السياق لا تتعلق بالسؤال نهائياً أو غير كافية تماماً، فقل: 'لم يتم العثور على إجابة في محتوى الموقع المقدم.'\n"
    "- لا تختلق معلومات غير موجودة في السياق.\n\n"
    "السؤال: {question}\n\n"
    "السياق:\n{context}\n\n"
    "الإجابة:"
)


def _rag_gemini(question: str, context: str) -> str:
    import google.generativeai as genai
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY missing")
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel(GEMINI_LLM)
    resp = model.generate_content(
        RAG_PROMPT.format(question=question, context=context)
    )
    return (resp.text or "").strip()


def _rag_groq(question: str, context: str) -> str:
    from groq import Groq
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY missing")
    client = Groq(api_key=GROQ_API_KEY)
    resp = client.chat.completions.create(
        model=GROQ_LLM,
        messages=[
            {"role": "system",
             "content": "أنت مساعد للإجابة على الأسئلة بالعربية بدقة وأمانة."},
            {"role": "user",
             "content": RAG_PROMPT.format(question=question, context=context)},
        ],
        temperature=0.3,
    )
    return resp.choices[0].message.content.strip()


def generate_rag(question: str, backend: str | None = None) -> dict:
    backend = (backend or SUMMARIZER).lower()
    results = search_gen(question, k=6)
    logger.info(f"RAG search for: {question[:80]}... | Found {len(results)} results")
    if not results:
        logger.warning("No search results found")
        return {"answer": "لم يتم العثور على معلومات ذات صلة في الأرشيف.", "sources": []}

    context = "\n\n".join(
        f"[{i+1}] {r['title']}\n{r['text']}" for i, r in enumerate(results)
    )
    logger.info(f"Context length: {len(context)} chars from {len(results)} sources")

    try:
        if backend == "gemini":
            answer = _rag_gemini(question, context)
        elif backend == "groq":
            answer = _rag_groq(question, context)
        else:
            raise ValueError(f"unknown backend: {backend}")
        logger.info(f"LLM answer: {answer[:200]}...")
    except Exception as e:
        logger.error(f"LLM generation failed: {e}")
        raise

    return {
        "answer": answer,
        "sources": results,
    }