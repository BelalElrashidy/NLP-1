"""End-to-end ingest: audio → transcript → chunks → embed → summary."""
from __future__ import annotations
from pathlib import Path
import shutil

from .config import RAW_DIR
from .asr import transcribe, get_segments, get_words
from .chunker import chunk_transcript
from .index import add_chunks
from .summarize import get_or_create


def ingest(audio_path: str | Path, copy_to_raw: bool = True,
           do_summary: bool = True) -> dict:
    audio_path = Path(audio_path)
    if copy_to_raw and audio_path.parent != RAW_DIR:
        dest = RAW_DIR / audio_path.name
        if not dest.exists():
            shutil.copy2(audio_path, dest)
        audio_path = dest

    audio_id = audio_path.stem
    transcript = transcribe(audio_path)
    segs = get_segments(transcript)
    words = get_words(transcript)
    full_text = " ".join(s["text"] for s in segs).strip()

    chunks = chunk_transcript(transcript, audio_id)
    add_chunks(chunks, str(audio_path))

    summary = None
    if do_summary and full_text:
        summary = get_or_create(audio_id, full_text)

    return {
        "audio_id": audio_id,
        "audio_path": str(audio_path),
        "transcript": full_text,
        "segments": segs,
        "words": words,
        "chunks": chunks,
        "summary": summary,
    }
