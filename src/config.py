"""Central config loader."""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CACHE_DIR = DATA_DIR / "cache"
INDEX_DIR = DATA_DIR / "index"
GEN_DIR = DATA_DIR / "gen"

for d in (RAW_DIR, CACHE_DIR, INDEX_DIR, GEN_DIR):
    d.mkdir(parents=True, exist_ok=True)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

ASR_MODEL = os.getenv("ASR_MODEL", "whisper-large-v3")
GROQ_LLM = os.getenv("GROQ_LLM", "llama-3.3-70b-versatile")
GEMINI_LLM = os.getenv("GEMINI_LLM", "gemini-2.0-flash")
EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")
SUMMARIZER = os.getenv("SUMMARIZER", "groq").lower()

INDEX_PATH = INDEX_DIR / "faiss.index"
META_PATH = INDEX_DIR / "meta.parquet"
SUMMARY_PATH = INDEX_DIR / "summaries.parquet"

CHUNK_TARGET_SEC = 45
CHUNK_MAX_SEC = 60
LONG_AUDIO_THRESHOLD = 30  # below this, treat as single chunk
