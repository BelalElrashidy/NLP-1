"""Arabic-aware ROUGE. Input CSV: audio_id, reference_summary."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import pandas as pd
from rouge_score import rouge_scorer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.summarize import get_summary
from eval.ar_text import normalize


def run(csv_path: str, out_path: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if not {"audio_id", "reference_summary"}.issubset(df.columns):
        raise ValueError("CSV needs columns: audio_id, reference_summary")
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"],
                                      use_stemmer=False)
    rows = []
    for _, r in df.iterrows():
        hyp = get_summary(r["audio_id"])
        if not hyp:
            rows.append({"audio_id": r["audio_id"], "error": "no summary"})
            continue
        ref_n = normalize(r["reference_summary"])
        hyp_n = normalize(hyp)
        s = scorer.score(ref_n, hyp_n)
        rows.append({
            "audio_id": r["audio_id"],
            "rouge1_f": s["rouge1"].fmeasure,
            "rouge2_f": s["rouge2"].fmeasure,
            "rougeL_f": s["rougeL"].fmeasure,
        })
    out = pd.DataFrame(rows)
    for k in ("rouge1_f", "rouge2_f", "rougeL_f"):
        if k in out:
            print(f"mean {k}: {out[k].mean():.4f}")
    if out_path:
        out.to_csv(out_path, index=False)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run(a.csv, a.out)
