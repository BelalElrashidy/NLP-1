"""
Comprehensive Evaluation Pipeline.

Evaluates:
1. ASR (WER/CER) for all audio files
2. Summarization (ROUGE) when reference summaries exist
3. RAG retrieval and answer quality using gen archive

Saves:
- asr_evaluation_results.csv: per-file ASR metrics
- summary_evaluation_results.csv: per-file summarization metrics  
- rag_evaluation_results.csv: per-query RAG metrics
- overall_metrics.json: aggregated metrics for all modes
"""
from __future__ import annotations
import sys
import json
from pathlib import Path
import pandas as pd
import numpy as np
from jiwer import wer, cer
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.asr import transcribe
from src.summarize import summarize as generate_summary
from src.gen_rag import generate_rag, search_gen
from eval.ar_text import normalize
from src.pipeline import ingest

TEXT_CSV = "data/raw/text.csv"
RESULTS_DIR = Path("evaluation_results")
ASR_CSV = RESULTS_DIR / "asr_results.csv"
SUMMARY_CSV = RESULTS_DIR / "summary_results.csv"
RAG_CSV = RESULTS_DIR / "rag_results.csv"
OVERALL_JSON = RESULTS_DIR / "overall_metrics.json"

# Sample questions for RAG evaluation (based on gen archive content)
RAG_TEST_QUERIES = [
    {
        "query": "ما حكم الصلاة في أوقاتها المحددة",
        "expected_topics": ["صلاة", "وقت", "موقوت"],
    },
    {
        "query": "حكم الجمع بين الصلوات",
        "expected_topics": ["جمع", "صلاة", "عذر"],
    },
    {
        "query": "حقوق الزوجة على زوجها",
        "expected_topics": ["زوجة", "حق", "نفقة"],
    },
    {
        "query": "حكم أخذ المهندس نسبة من البناء",
        "expected_topics": ["مهندس", "نسبة", "بناء"],
    },
    {
        "query": "كيف يصلي المريض",
        "expected_topics": ["صلاة", "مريض", "جلوس"],
    },
]


def ensure_dirs():
    RESULTS_DIR.mkdir(exist_ok=True)


def evaluate_asr(df_audios: pd.DataFrame) -> pd.DataFrame:
    """Evaluate ASR quality with WER/CER."""
    print("\n" + "=" * 60)
    print("  🎙️  ASR Evaluation (WER/CER)")
    print("=" * 60)
    
    results = []
    for _, row in df_audios.iterrows():
        filename = str(row["audio_filename"]).strip()
        path = Path("data/raw") / filename
        
        ref_transcript = str(row["reference_transcript"]).strip()
        
        if not path.exists() or not ref_transcript:
            continue
        
        # Transcribe
        transcript_dict = transcribe(path)
        segs = transcript_dict.get("segments", [])
        hyp_transcript = " ".join(s.get("text", "").strip() for s in segs).strip()
        
        # Calculate metrics
        w = wer(normalize(ref_transcript), normalize(hyp_transcript))
        c = cer(normalize(ref_transcript), normalize(hyp_transcript))
        
        results.append({
            "audio_filename": filename,
            "wer": w,
            "cer": c,
            "reference": ref_transcript,
            "hypothesis": hyp_transcript,
        })
        print(f"  {filename}: WER={w:.3f}, CER={c:.3f}")
    
    df = pd.DataFrame(results)
    df.to_csv(ASR_CSV, index=False)
    print(f"\n✅ ASR results saved to {ASR_CSV}")
    return df


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def evaluate_summarization(df_audios: pd.DataFrame) -> pd.DataFrame:
    """Evaluate summarization quality with ROUGE + semantic similarity."""
    print("\n" + "=" * 60)
    print("  📝 Summarization Evaluation (Semantic + ROUGE)")
    print("=" * 60)
    
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    embedder = SentenceTransformer("intfloat/multilingual-e5-small")
    results = []
    
    for _, row in df_audios.iterrows():
        filename = str(row["audio_filename"]).strip()
        path = Path("data/raw") / filename
        
        ref_summary = str(row["reference_summary"]).strip()
        ref_transcript = str(row["reference_transcript"]).strip()
        
        if not path.exists() or not ref_summary or not ref_transcript:
            continue
        
        # Generate summary
        try:
            hyp_summary = generate_summary(ref_transcript)
        except Exception as e:
            print(f"  ⚠️  Failed to summarize {filename}: {e}")
            continue
        
        # Calculate ROUGE
        s = scorer.score(normalize(ref_summary), normalize(hyp_summary))
        
        # Calculate semantic similarity (more meaningful for Arabic)
        ref_emb = embedder.encode(ref_summary, convert_to_numpy=True)
        hyp_emb = embedder.encode(hyp_summary, convert_to_numpy=True)
        sem_sim = cosine_similarity(ref_emb, hyp_emb)
        
        results.append({
            "audio_filename": filename,
            "rouge1_f": s["rouge1"].fmeasure,
            "rouge2_f": s["rouge2"].fmeasure,
            "rougeL_f": s["rougeL"].fmeasure,
            "semantic_sim": sem_sim,
            "reference_summary": ref_summary,
            "generated_summary": hyp_summary,
        })
        print(f"  {filename}: Semantic={sem_sim:.3f}, ROUGE-1={s['rouge1'].fmeasure:.3f}")
    
    df = pd.DataFrame(results)
    df.to_csv(SUMMARY_CSV, index=False)
    print(f"\n✅ Summarization results saved to {SUMMARY_CSV}")
    return df


def evaluate_rag() -> pd.DataFrame:
    """Evaluate RAG retrieval and answer quality."""
    print("\n" + "=" * 60)
    print("  🔍 RAG Evaluation (Retrieval + Generation)")
    print("=" * 60)
    
    results = []
    
    for test_case in RAG_TEST_QUERIES:
        query = test_case["query"]
        expected_topics = test_case["expected_topics"]
        
        # Search
        search_results = search_gen(query, k=6)
        
        # Generate RAG answer
        rag_result = generate_rag(query)
        answer = rag_result["answer"]
        
        # Check if answer contains expected topics
        answer_lower = answer.lower()
        topic_hits = sum(1 for topic in expected_topics if topic in answer_lower)
        topic_coverage = topic_hits / len(expected_topics) if expected_topics else 0
        
        # Check if answer is informative (not just the fallback message)
        fallback_phrase = "لم يتم العثور على إجابة"
        has_fallback = fallback_phrase in answer
        
        # Calculate Precision and Recall for retrieval
        # Precision: % of retrieved docs that contain at least one expected topic
        relevant_retrieved = 0
        found_topics = set()
        for doc in search_results:
            doc_text = (doc.get("text") or "").lower()
            doc_relevant = False
            for topic in expected_topics:
                if topic in doc_text:
                    doc_relevant = True
                    found_topics.add(topic)
            if doc_relevant:
                relevant_retrieved += 1
        
        precision = (relevant_retrieved / len(search_results) * 100) if search_results else 0
        recall = (len(found_topics) / len(expected_topics) * 100) if expected_topics else 0
        f1_score = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0
        
        results.append({
            "query": query,
            "retrieval_count": len(search_results),
            "relevant_retrieved": relevant_retrieved,
            "precision": round(precision, 1),
            "recall": round(recall, 1),
            "f1_score": round(f1_score, 1),
            "top_score": search_results[0]["score"] if search_results else 0,
            "answer_length": len(answer),
            "topic_coverage": round(topic_coverage * 100, 1),
            "has_fallback": has_fallback,
            "answer": answer[:200] + "..." if len(answer) > 200 else answer,
        })
        
        status = "✅" if not has_fallback and topic_coverage > 0.5 else "⚠️"
        print(f"  {status} {query[:50]}...")
        print(f"     Retrieved: {len(search_results)} docs, Precision: {precision:.1f}%, Recall: {recall:.1f}%, F1: {f1_score:.1f}%")
    
    df = pd.DataFrame(results)
    df.to_csv(RAG_CSV, index=False)
    print(f"\n✅ RAG results saved to {RAG_CSV}")
    return df


def compute_overall_metrics(asr_df: pd.DataFrame, summary_df: pd.DataFrame, rag_df: pd.DataFrame):
    """Compute and save overall aggregated metrics."""
    print("\n" + "=" * 60)
    print("  📊 Overall Metrics Summary")
    print("=" * 60)
    
    metrics = {
        "asr": {
            "mean_wer": float(asr_df["wer"].mean()) if not asr_df.empty and "wer" in asr_df else None,
            "mean_cer": float(asr_df["cer"].mean()) if not asr_df.empty and "cer" in asr_df else None,
        },
        "summarization": {
            "mean_semantic_sim": float(summary_df["semantic_sim"].mean()) if not summary_df.empty and "semantic_sim" in summary_df else None,
            "mean_rouge1": float(summary_df["rouge1_f"].mean()) if not summary_df.empty and "rouge1_f" in summary_df else None,
            "mean_rouge2": float(summary_df["rouge2_f"].mean()) if not summary_df.empty and "rouge2_f" in summary_df else None,
            "mean_rougeL": float(summary_df["rougeL_f"].mean()) if not summary_df.empty and "rougeL_f" in summary_df else None,
        },
        "rag": {
            "mean_precision": float(rag_df["precision"].mean()) if not rag_df.empty else None,
            "mean_recall": float(rag_df["recall"].mean()) if not rag_df.empty else None,
            "mean_f1": float(rag_df["f1_score"].mean()) if not rag_df.empty else None,
            "mean_topic_coverage": float(rag_df["topic_coverage"].mean()) if not rag_df.empty else None,
        },
    }
    
    # Save as JSON
    with open(OVERALL_JSON, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    
    # Also save as CSV for easy reading
    rows = []
    for mode, mode_metrics in metrics.items():
        for metric, value in mode_metrics.items():
            rows.append({
                "mode": mode,
                "metric": metric,
                "value": value if value is not None else "N/A",
            })
    
    overall_df = pd.DataFrame(rows)
    overall_df.to_csv(RESULTS_DIR / "overall_metrics.csv", index=False)
    
    print("\n📈 Results:")
    print(f"  ASR: WER={metrics['asr']['mean_wer']*100:.1f}%, CER={metrics['asr']['mean_cer']*100:.1f}%")
    print(f"  Summarization: Semantic={metrics['summarization']['mean_semantic_sim']*100:.1f}%, ROUGE-1={metrics['summarization']['mean_rouge1']*100:.1f}%")
    print(f"  RAG: Precision={metrics['rag']['mean_precision']:.1f}%, Recall={metrics['rag']['mean_recall']:.1f}%, F1={metrics['rag']['mean_f1']:.1f}%")
    print(f"       Topic Coverage={metrics['rag']['mean_topic_coverage']:.1f}%")
    print(f"\n✅ Overall metrics saved to {OVERALL_JSON}")


def main():
    print("\n🚀 Starting Comprehensive Evaluation Pipeline...\n")
    ensure_dirs()
    
    # Load audio data
    if not Path(TEXT_CSV).exists():
        print(f"❌ {TEXT_CSV} not found. Cannot evaluate.")
        return
    
    df_audios = pd.read_csv(TEXT_CSV).fillna("")
    print(f"📖 Found {len(df_audios)} audio files to evaluate\n")
    
    # Run evaluations
    asr_df = evaluate_asr(df_audios)
    summary_df = evaluate_summarization(df_audios)
    rag_df = evaluate_rag()
    
    # Compute overall metrics
    compute_overall_metrics(asr_df, summary_df, rag_df)
    
    print("\n" + "=" * 60)
    print("✅ All evaluations complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()