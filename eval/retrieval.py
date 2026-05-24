"""Retrieval eval: P@K, R@K, MRR.

Input CSV: query, relevant_audio_ids   (semicolon-separated audio_ids)
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.search import search


def _eval_row(query: str, relevant: set[str], k: int) -> dict:
    res = search(query, k=k)
    retrieved_ids = [r["audio_id"] for r in res]
    hits = [aid for aid in retrieved_ids if aid in relevant]
    p_at_k = len(hits) / k if k else 0.0
    r_at_k = len(set(hits)) / len(relevant) if relevant else 0.0
    rr = 0.0
    for i, aid in enumerate(retrieved_ids, start=1):
        if aid in relevant:
            rr = 1.0 / i
            break
    return {"query": query, "p@k": p_at_k, "r@k": r_at_k, "rr": rr}


def run(csv_path: str, k: int = 5, out_path: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if not {"query", "relevant_audio_ids"}.issubset(df.columns):
        raise ValueError("CSV needs columns: query, relevant_audio_ids")
    rows = []
    for _, r in df.iterrows():
        relevant = {x.strip() for x in str(r["relevant_audio_ids"]).split(";") if x.strip()}
        rows.append(_eval_row(r["query"], relevant, k))
    out = pd.DataFrame(rows)
    print(f"P@{k}: {out['p@k'].mean():.4f}  ·  "
          f"R@{k}: {out['r@k'].mean():.4f}  ·  "
          f"MRR: {out['rr'].mean():.4f}")
    if out_path:
        out.to_csv(out_path, index=False)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run(a.csv, a.k, a.out)
