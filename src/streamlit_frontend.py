import streamlit as st
import time

from src.chat_core import build_rag, answer_question
from src.rewriter import UserContext

# ─────────────────────────── INIT ───────────────────────────

@st.cache_resource
def load_rag():
    st.write("Loading RAG...")
    retriever, chain = build_rag()
    st.write("RAG Loaded")
    return retriever, chain

retriever, chain = load_rag()


# ─────────────────────────── UI ───────────────────────────

st.title("HDP Medical RAG (Local Debug UI)")

question = st.text_input("Enter your question:")

use_context = st.checkbox("Use User Context")

ctx = None
if use_context:
    age = st.number_input("Age", value=0)
    gest_week = st.number_input("Gestational Week", value=0)
    trimester = st.selectbox("Trimester", ["", "first", "second", "third"])
    days_until_due = st.number_input("Days Until Due (negative = postpartum)", value=0)
    bp_sys = st.number_input("BP Systolic", value=0)
    bp_dia = st.number_input("BP Diastolic", value=0)

    ctx = UserContext(
        age=age or None,
        gestational_week=gest_week or None,
        trimester=trimester or None,
        days_until_due=days_until_due if days_until_due != 0 else None,
        bp_systolic=bp_sys or None,
        bp_diastolic=bp_dia or None,
    )


# ─────────────────────────── RUN ───────────────────────────

if st.button("Ask"):
    if not question.strip():
        st.warning("Enter a question")
    else:
        start = time.time()

        result = answer_question(
            question=question,
            retriever=retriever,
            chain=chain,
            user_context=ctx,
            use_cache=False,
            debug=True,
        )

        end = time.time()

        # ─────────────────────────── OUTPUT ───────────────────────────

        st.subheader("Answer")
        st.write(result.answer)

        st.subheader("Sources")
        for s in result.sources:
            st.write(s)

        st.subheader("Latency")
        st.write(f"Total: {result.latency_total}s")
        st.write(f"Retrieval: {result.latency_retrieval}s")
        st.write(f"LLM: {result.latency_llm}s")

        # ─────────────────────────── DEBUG PANEL ───────────────────────────

        if result.debug:
            st.subheader("Debug Info")

            st.write("**Original Query:**", result.debug.rewrite_original)
            st.write("**Rewritten Query:**", result.debug.rewrite_query)
            st.write("**Path Taken:**", result.debug.path_taken)
            st.write("**Rewrite Reasons:**", result.debug.rewrite_reasons)

            st.write("**Docs Retrieved (raw):**", result.debug.retrieved_raw_count)
            st.write("**Docs After Filter:**", result.debug.retrieved_after_filter)
            st.write("**Docs After Re-rank:**", result.debug.retrieved_after_rerank)
            st.write("**Context Length:**", result.debug.context_chars)
            st.write("**Context Utilization:**", f"{result.debug.retrieval_utilization:.0%}")
            st.write("**Score Threshold:**", result.debug.score_threshold)

            st.write("**Finish Reason:**", result.debug.finish_reason or "unknown")
            st.write("**Truncated:**", result.debug.truncated)
            st.write("**Answer Word Count:**", result.debug.answer_word_count)

            if result.debug.context_hint:
                with st.expander("Context Hint (sent to LLM)"):
                    st.write(result.debug.context_hint)

            with st.expander("Context Preview"):
                st.write(result.debug.context_preview)

            with st.expander("Retrieval Queries"):
                for i, q in enumerate(result.debug.retrieval_queries):
                    st.write(f"[{i+1}] {q}")

            if result.debug.rewrite_divergence is not None:
                st.write("**Rewrite Divergence:**", f"{result.debug.rewrite_divergence:.2f}")

