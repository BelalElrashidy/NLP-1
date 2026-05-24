"""Streamlit UI: upload, library, search, eval."""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import streamlit as st

from src.config import RAW_DIR, SUMMARIZER
from src.pipeline import ingest
from src.search import search
from src.index import load as load_index, reset as reset_index
from src.summarize import get_summary, summarize
from src.gen_rag import generate_rag

st.set_page_config(page_title="Arabic Audio Search", layout="wide")
st.title("نظام تحليل الصوت العربي · Arabic Audio Understanding")

tab_up, tab_lib, tab_search, tab_eval, tab_admin = st.tabs(
    ["رفع · Upload", "المكتبة · Library", "بحث · Search", "تقييم · Evaluation", "إدارة · Admin"]
)

# --- Upload ---
with tab_up:
    st.subheader("تسجيل أو رفع ملف صوتي")
    
    input_method = st.radio(
        "طريقة الإدخال",
        ["تسجيل صوتي · Record", "رفع ملف · Upload"],
        horizontal=True,
    )
    
    audio_bytes = None
    uploaded = None
    if input_method == "تسجيل صوتي · Record":
        audio_input = st.audio_input("اضغط للتسجيل")
        if audio_input:
            audio_bytes = audio_input.getvalue()
    else:
        uploaded = st.file_uploader("اختر ملفًا (wav/mp3/m4a/flac)",
                                    type=["wav", "mp3", "m4a", "flac", "ogg"])
        if uploaded:
            audio_bytes = uploaded.getvalue()
    
    mode = st.radio(
        "اختر العملية",
        ["تلخيص · Summarize", "بحث ذكي · RAG"],
        horizontal=True,
    )
    
    rag_question = ""
    if mode == "بحث ذكي · RAG":
        st.info("سيتم استخدام النص المفرغ من الصوت للبحث في الأرشيف")
        rag_question = st.text_input(
            "تحسين السؤال (اختياري)",
            placeholder="اتركه فارغًا لاستخدام النص المفرغ كما هو"
        )
    
    if audio_bytes and st.button("ابدأ المعالجة"):
        if input_method == "تسجيل صوتي · Record":
            from datetime import datetime
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = RAW_DIR / f"recording_{ts}.wav"
        else:
            save_path = RAW_DIR / uploaded.name
        save_path.write_bytes(audio_bytes)
        
        with st.spinner("جارٍ التفريغ والفهرسة..."):
            do_summary = mode == "تلخيص · Summarize"
            res = ingest(save_path, copy_to_raw=False, do_summary=do_summary)
        st.success(f"تمت المعالجة: {res['audio_id']}  ·  "
                   f"{len(res['chunks'])} مقطعًا")
        st.audio(str(save_path))

        if mode == "تلخيص · Summarize" and res["summary"]:
            st.markdown("### الملخص")
            st.write(res["summary"])
        elif mode == "بحث ذكي · RAG":
            question = rag_question or res["transcript"]
            with st.spinner("جارٍ البحث في الأرشيف والإجابة..."):
                rag_res = generate_rag(question)
            st.markdown("### إجابة البحث الذكي")
            st.write(rag_res["answer"])
            with st.expander("المصادر المستخدمة"):
                for src in rag_res["sources"]:
                    st.markdown(
                        f"**{src['title']}**  ·  درجة: `{src['score']:.3f}`"
                    )
                    st.write(src["text"][:300] + "...")
                    if src["url"]:
                        st.caption(f"[رابط المصدر]({src['url']})")

        with st.expander("النص الكامل"):
            st.write(res["transcript"])
        
        # Word-level timestamps
        if res.get("words"):
            with st.expander("⏱️ الكلمات مع التوقيتات · Word Timestamps"):
                words_df = pd.DataFrame(res["words"])
                if not words_df.empty:
                    # Format times as mm:ss.ms
                    words_df["start_fmt"] = words_df["start"].apply(
                        lambda x: f"{int(x//60):02d}:{x%60:05.2f}"
                    )
                    words_df["end_fmt"] = words_df["end"].apply(
                        lambda x: f"{int(x//60):02d}:{x%60:05.2f}"
                    )
                    words_df["duration"] = (words_df["end"] - words_df["start"]).round(3)
                    
                    st.dataframe(
                        words_df[["word", "start_fmt", "end_fmt", "duration"]].rename(
                            columns={
                                "word": "الكلمة",
                                "start_fmt": "البداية",
                                "end_fmt": "النهاية",
                                "duration": "المدة (ث)",
                            }
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )
                    
                    st.caption(f"إجمالي الكلمات: {len(words_df)}")
        
# --- Library ---
with tab_lib:
    st.subheader("الملفات المفهرسة")
    idx, meta = load_index()
    if meta is None or meta.empty:
        st.info("لا توجد ملفات بعد.")
    else:
        # Only show rows with real audio files (skip archive/context CSVs)
        audio_exts = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}
        meta = meta[meta["audio_path"].apply(lambda p: Path(p).suffix.lower() in audio_exts)]
        if meta.empty:
            st.info("لا توجد ملفات صوتية مفهرسة.")
        else:
            agg = (meta.groupby("audio_id")
                   .agg(chunks=("chunk_id", "count"),
                        duration=("end", "max"),
                        audio_path=("audio_path", "first"))
                   .reset_index())
            st.dataframe(agg, use_container_width=True)
            sel = st.selectbox("اختر ملفًا", agg["audio_id"].tolist())
            if sel:
                row = agg[agg["audio_id"] == sel].iloc[0]
                audio_path = row["audio_path"]
                if Path(audio_path).exists():
                    st.audio(audio_path)
                else:
                    st.warning(f"الملف غير موجود: {audio_path}")
                s = get_summary(sel)
                if s:
                    st.markdown("**الملخص:** " + s)
                with st.expander("المقاطع"):
                    st.dataframe(meta[meta["audio_id"] == sel]
                                 [["chunk_id", "start", "end", "text"]],
                                 use_container_width=True)
                
                # Show word-level timestamps
                with st.expander("⏱️ الكلمات مع التوقيتات"):
                    from src.asr import transcribe, get_words
                    try:
                        transcript_dict = transcribe(audio_path)
                        words = get_words(transcript_dict)
                        if words:
                            words_df = pd.DataFrame(words)
                            words_df["start_fmt"] = words_df["start"].apply(
                                lambda x: f"{int(x//60):02d}:{x%60:05.2f}"
                            )
                            words_df["end_fmt"] = words_df["end"].apply(
                                lambda x: f"{int(x//60):02d}:{x%60:05.2f}"
                            )
                            words_df["duration"] = (words_df["end"] - words_df["start"]).round(3)
                            st.dataframe(
                                words_df[["word", "start_fmt", "end_fmt", "duration"]].rename(
                                    columns={
                                        "word": "الكلمة",
                                        "start_fmt": "البداية",
                                        "end_fmt": "النهاية",
                                        "duration": "المدة (ث)",
                                    }
                                ),
                                use_container_width=True,
                                hide_index=True,
                            )
                            st.caption(f"إجمالي الكلمات: {len(words_df)}")
                        else:
                            st.info("لا توجد توقيتات كلمات متاحة.")
                    except Exception as e:
                        st.error(f"تعذر استخراج توقيتات الكلمات: {e}")

# --- Search ---
with tab_search:
    st.subheader("بحث دلالي داخل الصوت")
    q = st.text_input("اكتب استعلامك بالعربية")
    k = st.slider("عدد النتائج", 1, 20, 5)
    if q:
        results = search(q, k=k)
        if not results:
            st.warning("لا توجد نتائج. أضف ملفات أولًا.")
        for r in results:
            with st.container(border=True):
                st.markdown(
                    f"**{r['audio_id']}**  ·  درجة: `{r['score']:.3f}`  "
                    f"·  [{r['start']:.1f}s → {r['end']:.1f}s]"
                )
                st.write(r["text"])
                try:
                    st.audio(r["audio_path"], start_time=int(r["start"]))
                except Exception as e:
                    st.error(f"تعذّر تشغيل الصوت: {e}")

# --- Evaluation ---
with tab_eval:
    st.subheader("📊 تقييم أداء النظام · System Evaluation")
    
    results_dir = Path("evaluation_results")
    overall_json = results_dir / "overall_metrics.json"
    asr_csv = results_dir / "asr_results.csv"
    summary_csv = results_dir / "summary_results.csv"
    rag_csv = results_dir / "rag_results.csv"
    
    if not overall_json.exists():
        st.warning("لم يتم العثور على نتائج التقييم. قم بتشغيل `python run_eval.py` أولاً.")
    else:
        import json
        with open(overall_json, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        
        # ASR Metrics
        st.markdown("### 🎙️ التعرف على الكلام · ASR")
        asr = metrics.get("asr", {})
        cols = st.columns(2)
        cols[0].metric("WER", f"{asr.get('mean_wer', 0)*100:.1f}%", help="Word Error Rate (lower is better)")
        cols[1].metric("CER", f"{asr.get('mean_cer', 0)*100:.1f}%", help="Character Error Rate (lower is better)")
        
        if asr_csv.exists():
            asr_df = pd.read_csv(asr_csv)
            if not asr_df.empty:
                with st.expander("تفاصيل ASR"):
                    st.dataframe(asr_df[["audio_filename", "wer", "cer"]].style.format({"wer": "{:.3f}", "cer": "{:.3f}"}), use_container_width=True)
                    st.bar_chart(asr_df.set_index("audio_filename")[["wer", "cer"]], use_container_width=True)
        
        st.divider()
        
        # Summarization Metrics
        st.markdown("### 📝 التلخيص · Summarization")
        summ = metrics.get("summarization", {})
        cols = st.columns(4)
        cols[0].metric("Semantic Sim", f"{summ.get('mean_semantic_sim', 0)*100:.1f}%", help="Embedding-based meaning similarity (main metric)")
        cols[1].metric("ROUGE-1", f"{summ.get('mean_rouge1', 0)*100:.1f}%", help="Unigram overlap")
        cols[2].metric("ROUGE-2", f"{summ.get('mean_rouge2', 0)*100:.1f}%", help="Bigram overlap")
        cols[3].metric("ROUGE-L", f"{summ.get('mean_rougeL', 0)*100:.1f}%", help="Longest common subsequence")
        
        if summary_csv.exists():
            sum_df = pd.read_csv(summary_csv)
            if not sum_df.empty:
                with st.expander("تفاصيل التلخيص"):
                    st.dataframe(sum_df[["audio_filename", "semantic_sim", "rouge1_f", "rouge2_f", "rougeL_f"]].style.format({
                        "semantic_sim": "{:.3f}", "rouge1_f": "{:.3f}", "rouge2_f": "{:.3f}", "rougeL_f": "{:.3f}"
                    }), use_container_width=True)
                    st.bar_chart(sum_df.set_index("audio_filename")[["semantic_sim", "rouge1_f", "rouge2_f", "rougeL_f"]], use_container_width=True)
        
        st.divider()
        
        # RAG Metrics
        st.markdown("### 🔍 البحث الذكي · RAG")
        rag = metrics.get("rag", {})
        cols = st.columns(4)
        cols[0].metric("Precision", f"{rag.get('mean_precision', 0):.1f}%", help="% of retrieved docs that are relevant")
        cols[1].metric("Recall", f"{rag.get('mean_recall', 0):.1f}%", help="% of expected topics found in retrieved docs")
        cols[2].metric("F1 Score", f"{rag.get('mean_f1', 0):.1f}%", help="Harmonic mean of Precision and Recall")
        cols[3].metric("Topic Coverage", f"{rag.get('mean_topic_coverage', 0):.1f}%", help="% of expected topics covered in answer")
        
        if rag_csv.exists():
            rag_df = pd.read_csv(rag_csv)
            if not rag_df.empty:
                with st.expander("تفاصيل RAG"):
                    st.dataframe(rag_df[["query", "precision", "recall", "f1_score", "topic_coverage"]], use_container_width=True)

# --- Admin ---
with tab_admin:
    st.subheader("إدارة الفهرس")
    st.write(f"**Summarizer backend:** `{SUMMARIZER}`")
    if st.button("⚠️ مسح الفهرس", type="secondary"):
        reset_index()
        st.success("تم المسح. أعد تحميل الصفحة.")
