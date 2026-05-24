"""WER eval. Input CSV: audio_path, reference."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import pandas as pd
from jiwer import wer, cer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.asr import transcribe, get_segments
from eval.ar_text import normalize


def run(csv_path: str, out_path: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if not {"audio_path", "reference"}.issubset(df.columns):
        raise ValueError("CSV needs columns: audio_path, reference")
    rows = []
    for _, r in df.iterrows():
        tr = transcribe(r["audio_path"])
        hyp_raw = " ".join(s["text"] for s in get_segments(tr))
        ref_n = normalize(r["reference"])
        hyp_n = normalize(hyp_raw)
        rows.append({
            "audio_path": r["audio_path"],
            "wer": wer(ref_n, hyp_n) if ref_n else None,
            "cer": cer(ref_n, hyp_n) if ref_n else None,
            "ref_len": len(ref_n.split()),
            "hyp": hyp_raw,
        })
    out = pd.DataFrame(rows)
    print(f"mean WER: {out['wer'].mean():.4f}  ·  mean CER: {out['cer'].mean():.4f}")
    if out_path:
        out.to_csv(out_path, index=False)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run(a.csv, a.out)
