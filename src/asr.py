"""ASR via Groq Whisper-large-v3 with disk cache."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Optional

from groq import Groq

from .config import GROQ_API_KEY, ASR_MODEL, CACHE_DIR


def _hash_file(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _cache_path(audio_path: Path) -> Path:
    return CACHE_DIR / f"{audio_path.stem}_{_hash_file(audio_path)}.json"


def transcribe(audio_path: str | Path, language: str = "ar",
               force: bool = False) -> dict:
    """Return Whisper verbose_json. Cached on disk."""
    audio_path = Path(audio_path)
    cache = _cache_path(audio_path)
    if cache.exists() and not force:
        return json.loads(cache.read_text(encoding="utf-8"))

    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY missing in env")

    client = Groq(api_key=GROQ_API_KEY)
    with open(audio_path, "rb") as f:
        resp = client.audio.transcriptions.create(
            file=(audio_path.name, f.read()),
            model=ASR_MODEL,
            language=language,
            response_format="verbose_json",
            timestamp_granularities=["segment", "word"],
        )

    # SDK returns pydantic-like; coerce to dict
    data = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
    cache.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def get_segments(transcript: dict) -> list[dict]:
    """Normalized segments: {start, end, text}."""
    segs = transcript.get("segments") or []
    out = []
    for s in segs:
        out.append({
            "start": float(s.get("start", 0.0)),
            "end": float(s.get("end", 0.0)),
            "text": (s.get("text") or "").strip(),
        })
    return out


def get_words(transcript: dict) -> list[dict]:
    """Normalized words with timestamps: {word, start, end}."""
    words = transcript.get("words") or []
    out = []
    for w in words:
        out.append({
            "word": (w.get("word") or "").strip(),
            "start": float(w.get("start", 0.0)),
            "end": float(w.get("end", 0.0)),
        })
    return out


def get_duration(transcript: dict) -> float:
    if transcript.get("duration") is not None:
        return float(transcript["duration"])
    segs = get_segments(transcript)
    return segs[-1]["end"] if segs else 0.0
