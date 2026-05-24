"""Summarization via Gemini or Groq Llama. Arabic-tuned prompt."""
from __future__ import annotations
from pathlib import Path
import pandas as pd

from .config import (GEMINI_API_KEY, GROQ_API_KEY, GEMINI_LLM, GROQ_LLM,
                     SUMMARIZER, SUMMARY_PATH)

PROMPT = (
    "أنت مساعد متخصص في تلخيص النصوص العربية.\n"
    "لخّص النص التالي بالعربية الفصحى في 3-6 جمل واضحة، "
    "مع الحفاظ على الأسماء والأرقام والمفاهيم الرئيسية. "
    "لا تضف معلومات من خارج النص.\n\n"
    "النص:\n{transcript}\n\nالملخص:"
)


def _summarize_gemini(text: str) -> str:
    import google.generativeai as genai
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY missing")
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel(GEMINI_LLM)
    resp = model.generate_content(PROMPT.format(transcript=text))
    return (resp.text or "").strip()


def _summarize_groq(text: str) -> str:
    from groq import Groq
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY missing")
    client = Groq(api_key=GROQ_API_KEY)
    resp = client.chat.completions.create(
        model=GROQ_LLM,
        messages=[
            {"role": "system",
             "content": "أنت مساعد لتلخيص النصوص العربية بدقة وأمانة."},
            {"role": "user", "content": PROMPT.format(transcript=text)},
        ],
        temperature=0.3,
    )
    return resp.choices[0].message.content.strip()


def summarize(text: str, backend: str | None = None) -> str:
    backend = (backend or SUMMARIZER).lower()
    if backend == "gemini":
        return _summarize_gemini(text)
    if backend == "groq":
        return _summarize_groq(text)
    raise ValueError(f"unknown backend: {backend}")


def _load_store() -> pd.DataFrame:
    if SUMMARY_PATH.exists():
        return pd.read_parquet(SUMMARY_PATH)
    return pd.DataFrame(columns=["audio_id", "summary", "backend"])


def get_or_create(audio_id: str, transcript_text: str,
                  backend: str | None = None) -> str:
    df = _load_store()
    hit = df[df["audio_id"] == audio_id]
    if not hit.empty:
        return hit.iloc[0]["summary"]
    s = summarize(transcript_text, backend=backend)
    row = pd.DataFrame([{"audio_id": audio_id, "summary": s,
                         "backend": (backend or SUMMARIZER)}])
    df = pd.concat([df, row], ignore_index=True)
    df.to_parquet(SUMMARY_PATH, index=False)
    return s


def get_summary(audio_id: str) -> str | None:
    df = _load_store()
    hit = df[df["audio_id"] == audio_id]
    return hit.iloc[0]["summary"] if not hit.empty else None
