# Arabic Audio Understanding & Retrieval

Speech → Text → Summary → Semantic Search pipeline for Arabic audio.

## Pipeline

```
audio → Whisper-large-v3 (Groq) → transcript + word/segment timestamps
                                       │
                  ┌────────────────────┴────────────────────┐
                  ▼                                         ▼
         summarizer (Gemini / Llama-3.3-70B)      chunker → multilingual-e5
                  │                                         │
                  ▼                                         ▼
              summary                           FAISS (IndexFlatIP, cosine)
                                                         │
                                                         ▼
                                       query → top-k chunks → audio offsets
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in GROQ_API_KEY + GEMINI_API_KEY
```

On macOS, install ffmpeg first because the app needs it to read mp3/m4a/ogg files:

```bash
brew install ffmpeg
```

## Run UI

```bash
streamlit run app.py
```

Tabs: Upload · Library · Search · Admin.

## Programmatic ingest

```python
from src.pipeline import ingest
res = ingest("data/raw/file.mp3")
```

## Eval

```bash
# WER  ─ csv columns: audio_path, reference
python -m eval.wer eval_data/wer.csv --out results/wer.csv

# ROUGE ─ csv columns: audio_id, reference_summary
python -m eval.rouge_ar eval_data/rouge.csv --out results/rouge.csv

# Retrieval ─ csv columns: query, relevant_audio_ids (semicolon-separated)
python -m eval.retrieval eval_data/queries.csv -k 5 --out results/retrieval.csv
```

## Datasets used

- Mozilla Common Voice (Arabic) — short clips, WER eval
- Arabic Speech Corpus — phonetic, WER eval
- MASC — long-form, summary + retrieval eval
- LDC2006S46 (Arabic Broadcast News) — long-form, optional

## Config

`.env` keys:

| key | default |
|-----|---------|
| `GROQ_API_KEY` | — |
| `GEMINI_API_KEY` | — |
| `SUMMARIZER` | `gemini` (or `groq`) |
| `EMBED_MODEL` | `intfloat/multilingual-e5-large` |
| `ASR_MODEL` | `whisper-large-v3` |
| `GROQ_LLM` | `llama-3.3-70b-versatile` |
| `GEMINI_LLM` | `gemini-2.0-flash` |

## Layout

```
src/
  config.py       env + paths
  asr.py          Groq Whisper + disk cache
  chunker.py      segment-level chunker, Arabic sentence boundaries
  embed.py        multilingual-e5 wrapper
  index.py        FAISS build/append/load
  summarize.py    Gemini / Groq backends
  search.py       query → top-k
  pipeline.py     end-to-end ingest
eval/
  ar_text.py      Arabic normalization
  wer.py
  rouge_ar.py
  retrieval.py
app.py            Streamlit UI
data/
  raw/            uploaded audio
  cache/          ASR JSON cache
  index/          faiss + parquet meta + summaries
```

## Notes

- Whisper transcripts cached by file SHA-1 — re-runs free.
- Audio < 30s = single chunk. Longer audio split on Whisper segment boundaries respecting Arabic sentence-end punctuation.
- Embeddings L2-normalized → `IndexFlatIP` == cosine similarity.
- ROUGE uses Arabic normalization (diacritic strip, alef unification, taa-marbuta → haa).
