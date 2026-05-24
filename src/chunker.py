"""Group Whisper segments into retrieval chunks."""
from __future__ import annotations
from typing import Iterable

from .config import CHUNK_TARGET_SEC, CHUNK_MAX_SEC, LONG_AUDIO_THRESHOLD
from .asr import get_duration, get_segments

AR_SENT_END = ("؟", "!", ".", "؟", "!", "؛")


def chunk_transcript(transcript: dict, audio_id: str) -> list[dict]:
    """Return list of {audio_id, chunk_id, text, start, end}."""
    segs = get_segments(transcript)
    if not segs:
        return []

    dur = get_duration(transcript)
    if dur <= LONG_AUDIO_THRESHOLD:
        text = " ".join(s["text"] for s in segs).strip()
        return [{
            "audio_id": audio_id,
            "chunk_id": f"{audio_id}_0",
            "text": text,
            "start": segs[0]["start"],
            "end": segs[-1]["end"],
        }]

    chunks: list[dict] = []
    cur_text: list[str] = []
    cur_start = segs[0]["start"]
    cur_end = segs[0]["end"]
    idx = 0

    def flush():
        nonlocal cur_text, cur_start, cur_end, idx
        if not cur_text:
            return
        chunks.append({
            "audio_id": audio_id,
            "chunk_id": f"{audio_id}_{idx}",
            "text": " ".join(cur_text).strip(),
            "start": cur_start,
            "end": cur_end,
        })
        idx += 1
        cur_text = []

    for s in segs:
        if not cur_text:
            cur_start = s["start"]
        cur_text.append(s["text"])
        cur_end = s["end"]
        span = cur_end - cur_start
        ends_sentence = s["text"].endswith(AR_SENT_END)
        if span >= CHUNK_TARGET_SEC and ends_sentence:
            flush()
        elif span >= CHUNK_MAX_SEC:
            flush()
    flush()
    return chunks
