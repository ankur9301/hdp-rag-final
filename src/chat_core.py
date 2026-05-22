# chat_core.py
# ---------------------------------------------------------
# Production RAG Core  v7
#
# Changes from v6:
#   1. Smart Fallback System — replaces static "I don't know" with
#      context-aware messages + 3–5 suggested alternative queries
#   2. Three fallback triggers: no docs, weak docs, LLM "I don't know"
#   3. New FallbackResult in RAGResult.debug for diagnostics
#   4. Fallback suggestions sourced from query keywords, doc terms,
#      intent expansion, and optionally LLM generation
#   5. Existing pipeline unchanged — fallback is additive only
# ---------------------------------------------------------

from __future__ import annotations

import os
import re
import sys
import time
import hashlib
import logging
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple
from urllib.parse import urljoin

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.prompts import PromptTemplate

from src.gemini_adapter import GeminiPromptChain
from src.rewriter import (
    HybridRewriter,
    UserContext,
    RewriteResult,
    generate_retrieval_queries,
)
from src.session import SessionStore, ResolvedQuery
# Add at top of chat_core.py with other imports:
from src.intent_classifier import (
    classify_intent, Intent,
    build_emergency_response, build_greeting_response, build_offtopic_response,
)

 
from src.fallback import build_fallback_response, FallbackResult

load_dotenv()

logger = logging.getLogger(__name__)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# LOGGING SETUP
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def _setup_logging():
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(logging.DEBUG)
        fmt = logging.Formatter("[%(levelname)s] %(message)s")
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)

_setup_logging()


# ─────────────────────────── CONFIG ───────────────────────────────
BASE_DIR = os.path.dirname(__file__)
DB_DIR = os.getenv("CHROMA_DIR", os.path.join(BASE_DIR, "chroma_db_dual"))
EMBEDDING_MODEL   = "sentence-transformers/all-MiniLM-L6-v2"
GEMINI_MODEL      = os.getenv("GEMINI_MODEL", "models/gemini-2.5-flash")

SCRAPED_PREFIXES = [
    "scraped_final_www_preeclampsia_org",
    "scraped_final_www_acog_org",
    "scraped_final_acog_womens_health",
]

DEFAULT_K               = 8      # bumped from 5 — more candidates before re-ranking
DEFAULT_SCORE_THRESHOLD = 0.15
MAX_CONTEXT_CHARS       = 5000
MAX_CHARS_PER_DOC       = 800
MAX_SOURCES_PER_URL     = 2
MAX_DISPLAY_SOURCES     = 2
RERANK_TOP_N            = 5      # re-ranker returns top 5 from the 8 candidates
CACHE_MAXSIZE           = 128
CACHE_TTL_SECONDS       = 3600

# ── Weak-doc detection threshold ──
# If the best re-ranked doc scores below this, treat as "weak docs" fallback.
# This is the composite re-rank score (0–1), not the vector similarity score.
WEAK_DOC_RERANK_THRESHOLD = 0.25

BLOCKED_EXTENSIONS = [
    ".pdf", ".ppsx", ".pptx", ".ppt",
    ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".bmp", ".ico",
    ".mp4", ".mp3", ".wav", ".avi",
    ".zip", ".tar", ".gz",
    ".doc", ".xls", ".xlsx",
]

BLOCKED_URL_SEGMENTS = [
    "/our-stories/", "/advocacy/", "/store/",
    "/giving/programs/quality-and-safety/resources",
    "/the-news/vision-grant-recipients",
    "/-/media/project/acog/acogorg/files/",
    "/-/media/project/acog/acogorg/images/",
    "/social-media/toolkits/",
    "/images/store/",
    "/frontend/assets/img/",
    "/public/frontend/assets/img/",
]

DOMAIN_TERMS = {
    "preeclampsia", "pre-eclampsia", "eclampsia", "hellp",
    "hypertension", "hypertensive", "blood pressure",
    "pregnancy", "pregnant", "prenatal", "antenatal",
    "postpartum", "postnatal", "after delivery",
    "gestational", "delivery", "labor", "labour",
    "proteinuria", "protein", "urine",
    "edema", "swelling",
    "seizure", "seizures", "convulsion",
    "magnesium", "magnesium sulfate",
    "placenta", "placental", "abruption",
    "fetal", "fetus", "baby",
    "systolic", "diastolic", "mmhg",
    "headache", "vision", "epigastric",
    "liver", "platelet", "creatinine",
    "antihypertensive", "labetalol", "nifedipine",
    "aspirin", "prophylaxis",
    "cesarean", "caesarean", "c-section",
    "induction", "induce",
    "trimester", "weeks gestation",
}

RERANK_STOPWORDS = frozenset([
    "the", "and", "for", "are", "was", "were", "been", "being",
    "have", "has", "had", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "shall", "not", "but", "with",
    "this", "that", "these", "those", "from", "into", "about",
    "than", "then", "also", "very", "just", "only", "more", "most",
    "some", "any", "each", "every", "all", "both", "few", "many",
    "such", "other", "your", "their", "our", "its", "his", "her",
    "who", "what", "when", "where", "how", "which", "whom",
    "after", "before", "during", "between", "through",
    "you", "they", "she", "him", "them",
    "pregnancy", "pregnant", "women", "health", "medical",
    "doctor", "care", "treatment", "condition", "risk",
])

SOURCE_AUTHORITY: List[Tuple[str, float]] = [
    ("acog.org/clinical",          1.0),
    ("acog.org/womens-health",     0.85),
    ("preeclampsia.org/clinical",  0.80),
    ("preeclampsia.org",           0.70),
    ("acog.org",                   0.65),
]
@dataclass
class DebugInfo:
    # Session resolution
    resolution_needed: Optional[bool]
    resolution_reason: Optional[str]
    resolved_query: Optional[str]
    resolution_latency_ms: Optional[int]

    # Rewriter
    path_taken: str
    rewrite_original: str
    rewrite_query: str
    rewrite_used_context: bool
    rewrite_reasons: List[str]
    rewrite_user_context: Optional[dict]
    rewrite_divergence: Optional[float]
    llm_prompt: Optional[str]
    llm_raw_response: Optional[str]
    llm_latency_ms: Optional[int]

    retrieval_queries: List[str]
    retrieved_raw_count: int
    retrieved_after_filter: int
    retrieved_after_rerank: int
    score_threshold: float
    context_chars: int
    context_preview: str
    context_full: str
    retrieval_utilization: float

    context_hint: str
    finish_reason: Optional[str]
    answer_word_count: int
    truncated: bool

    # Smart fallback (v7)
    fallback_triggered: bool = False
    fallback_trigger_reason: Optional[str] = None
    fallback_suggestions: Optional[List[str]] = None
    fallback_suggestion_source: Optional[str] = None
    fallback_latency_ms: Optional[int] = None


@dataclass
class CachedEntry:
    result: 'RAGResult'
    created_at: float


@dataclass
class RAGResult:
    answer: str
    sources: List[str]
    latency_total: float
    latency_retrieval: float
    latency_llm: float
    used_cached: bool = False
    debug: Optional[DebugInfo] = None
    suggestions: Optional[List[str]] = None   # v7: smart fallback suggestions


# ─────────────────────────── LOG FORMATTING ───────────────────────────
W = 72

def _log_header(title: str) -> None:
    print(f"\n{'=' * W}", flush=True)
    print(f"  {title}", flush=True)
    print(f"{'=' * W}", flush=True)

def _log_section(title: str) -> None:
    pad = max(0, W - len(title) - 4)
    print(f"\n-- {title} {'-' * pad}", flush=True)

def _log_kv(key: str, value, indent: int = 2) -> None:
    pad = " " * indent
    print(f"{pad}{key:<24}: {value}", flush=True)

def _log_footer() -> None:
    print(f"{'=' * W}\n", flush=True)


# ─────────────────────────── HELPERS ───────────────────────────
def unique_ordered(seq: List[str]) -> List[str]:
    seen, out = set(), []
    for x in seq:
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out


def to_canonical_url(raw: str) -> str:
    try:
        s = (raw or "").strip().replace("\\", "/")
        if not s:
            return ""
        if re.match(r"^https?://", s, flags=re.I):
            url = s
        else:
            for prefix in SCRAPED_PREFIXES:
                if prefix in s:
                    s = s.split(prefix, 1)[-1].lstrip("/")
            if s.startswith("womens-health"):
                url = urljoin("https://www.acog.org/", s)
            else:
                url = urljoin("https://www.preeclampsia.org/", s)
        url = re.sub(r"\.(txt|html)$", "", url, flags=re.I)
        url = re.sub(r"(\/)?index$", "", url, flags=re.I)
        return url
    except Exception:
        return (raw or "").strip()


def _truncate_at_boundary(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    window = text[:max_chars]
    for sep in ("\n\n", "\n"):
        idx = window.rfind(sep)
        if idx > max_chars * 0.5:
            return window[:idx].rstrip()
    for sep in (". ", ".\n", "."):
        idx = window.rfind(sep)
        if idx > max_chars * 0.5:
            return window[: idx + 1]
    return window


def build_context(docs) -> Tuple[str, List[str]]:
    urls: List[str] = []
    blocks: List[str] = []
    total_chars = 0
    source_count: Dict[str, int] = {}

    for d in docs:
        raw  = d.metadata.get("source", "") if hasattr(d, "metadata") else ""
        url  = to_canonical_url(raw)
        text = (d.page_content or "").strip() if hasattr(d, "page_content") else ""
        if not text:
            continue
        if source_count.get(url, 0) >= MAX_SOURCES_PER_URL:
            continue
        source_count[url] = source_count.get(url, 0) + 1

        text = _truncate_at_boundary(text, MAX_CHARS_PER_DOC)
        remaining = MAX_CONTEXT_CHARS - total_chars
        if remaining <= 0:
            break
        if len(text) > remaining:
            text = _truncate_at_boundary(text, remaining)

        block = f"{text}\n\nSource: {url}"
        blocks.append(block)
        urls.append(url)
        total_chars += len(block) + 8

    urls    = unique_ordered(urls)
    context = "\n\n---\n\n".join(blocks)
    return context, urls


def _is_good_doc(doc, min_domain_terms: int = 1) -> Tuple[bool, str]:
    text = (getattr(doc, "page_content", "") or "").strip()
    source = (getattr(doc, "metadata", {}) or {}).get("source", "").lower()

    if not text:
        return False, "empty_content"
    if len(text) < 80:
        return False, f"too_short({len(text)}chars)"

    sample = text[:500]
    null_count = sample.count("\x00")
    if null_count > 5:
        return False, f"null_bytes({null_count}_nulls_in_first_500chars)"

    weird_count = sum(1 for ch in sample if ord(ch) < 9 or ord(ch) > 126)
    weird_ratio = weird_count / max(1, len(sample))
    if weird_ratio > 0.08:
        return False, f"binary_content({weird_ratio:.0%}_weird_chars)"

    for ext in BLOCKED_EXTENSIONS:
        if ext in source:
            return False, f"blocked_extension({ext})"

    for seg in BLOCKED_URL_SEGMENTS:
        if seg in source:
            return False, f"blocked_url({seg[:40]})"

    text_lower = text.lower()
    domain_hits = sum(1 for term in DOMAIN_TERMS if term in text_lower)
    if domain_hits < min_domain_terms:
        return False, "off_topic(0_domain_terms_found)"

    return True, ""


def _get_source_authority(source: str) -> float:
    s = (source or "").lower()
    for pattern, score in SOURCE_AUTHORITY:
        if pattern in s:
            return score
    return 0.3


# ─────────────────────────── RE-RANKER v2 ───────────────────────────
def _extract_content_terms(text: str) -> set:
    """Extract meaningful terms, filtering out stopwords."""
    raw_terms = set(re.findall(r"[a-z]{3,}", text.lower()))
    return raw_terms - RERANK_STOPWORDS


def _rerank_docs(
    docs,
    query: str,
    top_n: int = RERANK_TOP_N,
    return_scores: bool = False,
) -> list:
    """
    Re-rank documents by relevance to query.

    v2.1 change: optional return_scores flag for weak-doc detection.
    When return_scores=True, returns list of (score, doc) tuples.
    """
    q_terms = _extract_content_terms(query)
    if not q_terms:
        result = [(0.0, d) for d in docs[:top_n]]
        return result if return_scores else [d for _, d in result]

    scored = []
    for doc in docs:
        text = (doc.page_content or "").lower()
        source = (doc.metadata.get("source", "") or "") if hasattr(doc, "metadata") else ""

        doc_terms = _extract_content_terms(text)
        overlap = len(q_terms & doc_terms) / max(len(q_terms), 1)
        length_score = min(len(text) / 500, 1.0)
        authority = _get_source_authority(source)
        composite = overlap * 0.65 + length_score * 0.20 + authority * 0.15

        scored.append((composite, doc))

    scored.sort(key=lambda x: x[0], reverse=True)
    scored = scored[:top_n]

    if return_scores:
        return scored
    return [doc for _, doc in scored]


# ─────────────────────────── CACHE ───────────────────────────
def _cache_key(text: str, ctx: Optional[UserContext] = None) -> str:
    q = (text or "").strip().lower()
    ctx_str = ""
    if ctx:
        ctx_str = (
            f"|gw={ctx.gestational_week}"
            f"|dd={ctx.days_until_due}"
            f"|bp={ctx.bp_systolic}/{ctx.bp_diastolic}"
            f"|ht={ctx.has_hypertension}"
        )
    return hashlib.sha256((q + ctx_str).encode("utf-8")).hexdigest()


def _trim_cache_if_needed(cache: Dict[str, CachedEntry]) -> None:
    now = time.time()
    expired = [k for k, v in cache.items() if now - v.created_at > CACHE_TTL_SECONDS]
    for k in expired:
        cache.pop(k, None)
    if len(cache) >= CACHE_MAXSIZE:
        remove_n = max(1, CACHE_MAXSIZE // 4)
        sorted_keys = sorted(cache.keys(), key=lambda k: cache[k].created_at)
        for k in sorted_keys[:remove_n]:
            cache.pop(k, None)


def _ctx_to_dict(ctx: Optional[UserContext]) -> Optional[dict]:
    if ctx is None:
        return None
    return {
        "age":              ctx.age,
        "gestational_week": ctx.gestational_week,
        "trimester":        ctx.trimester,
        "days_until_due":   ctx.days_until_due,
        "has_hypertension": ctx.has_hypertension,
        "bp_systolic":      ctx.bp_systolic,
        "bp_diastolic":     ctx.bp_diastolic,
        "bp_date":          ctx.bp_date,
    }


# ─────────────────────────── SMART FALLBACK HELPER ───────────────────────────

def _handle_smart_fallback(
    original_q: str,
    retrieval_query: str,
    user_context: Optional[UserContext],
    trigger_reason: str,
    retrieved_docs=None,
) -> Tuple[str, List[str], FallbackResult]:
    """
    Central fallback handler. Returns (answer_text, suggestions, fallback_result).
    Called from the three trigger points in answer_question().
    """
    fb = build_fallback_response(
        question=original_q,
        trigger_reason=trigger_reason,
        retrieved_docs=retrieved_docs,
        user_context=user_context,
        use_llm=True,
    )

    answer_text = fb.to_answer_text()
    return answer_text, fb.suggestions, fb


# ─────────────────────────── RETRIEVAL ───────────────────────────
def _retrieve_multi_query(retriever, queries: List[str]) -> List:
    all_docs = []
    seen_hashes = set()

    for q in queries:
        try:
            docs = retriever.invoke(q)
        except Exception as exc:
            logger.warning("Retrieval failed for query '%s': %s", q, exc)
            continue
        for d in docs:
            content = (d.page_content or "").strip()
            if not content:
                continue
            content_hash = hashlib.md5(content.encode()).hexdigest()
            if content_hash not in seen_hashes:
                seen_hashes.add(content_hash)
                all_docs.append(d)

    return all_docs


# ─────────────────────────── PROMPT ───────────────────────────
QA_PROMPT = PromptTemplate.from_template(
"""You are a medical information assistant specialising in hypertensive disorders of pregnancy (HDP).

{context_hint}

Instructions:
- Answer using ONLY the provided context below.
- Write at about a 6th-grade reading level.
- Use short, simple words and short sentences.
- Give one short direct paragraph first.
- Keep the full answer very short: about 40-90 words.
- If bullets help, use at most 2-3 very short bullets.
- Do NOT use headings like "Important Safety Information" or "Common symptoms".
- Do NOT sound like a textbook, brochure, or doctor handout.
- Do NOT repeat similar symptoms or extra background details.
- Focus only on the most important point that answers the question.
- Prioritize safety: mention warning signs or urgent symptoms in one plain sentence if needed.
- Apply any clinical context provided above when interpreting the answer.
- If the context is partially relevant, still provide the best possible answer from it.
- ONLY respond with "I don't know based on the available data." if the context has absolutely no relevant information.

Citations:
- Include 1-2 source citations at the END of the answer only.
- Format exactly as: (Source: URL)
- Do NOT cite after every sentence.
- Put citations on one final line only.

Style:
- Sound like you are talking to a regular person, not writing a report.
- Avoid long paragraphs, long lists, and medical jargon when simpler words work.
- Do not define terms unless the question asks for that.
- Stop once the answer is complete — do not add unnecessary details.

Context:
{context}

Question:
{question}

Answer:"""
)


# ─────────────────────────── CONTEXT HINT ───────────────────────────
def _build_context_hint(ctx: Optional[UserContext]) -> str:
    if ctx is None:
        return ""

    hints: List[str] = []

    sys_bp = ctx.bp_systolic
    dia_bp = ctx.bp_diastolic
    if sys_bp and dia_bp:
        if sys_bp >= 160 or dia_bp >= 110:
            hints.append(
                f"IMPORTANT: This patient's blood pressure is {sys_bp}/{dia_bp} mmHg, "
                "which meets the clinical threshold for SEVERE-RANGE hypertension "
                "in pregnancy (>=160 systolic OR >=110 diastolic). "
                "This is a medical emergency requiring urgent evaluation. "
                "Use this fact when interpreting the context to answer the question."
            )
        elif sys_bp >= 140 or dia_bp >= 90:
            hints.append(
                f"Note: This patient's blood pressure is {sys_bp}/{dia_bp} mmHg, "
                "which meets the diagnostic threshold for hypertension in pregnancy "
                "(>=140/90). Use this fact when interpreting the context."
            )
        else:
            hints.append(
                f"Note: This patient's blood pressure is {sys_bp}/{dia_bp} mmHg. "
                "Use this fact when interpreting the context."
            )

    if isinstance(ctx.days_until_due, int):
        if ctx.days_until_due < 0:
            days_pp = abs(ctx.days_until_due)
            if days_pp <= 42:
                hints.append(
                    "Note: This patient is in the early postpartum period "
                    "(<=6 weeks after delivery)."
                )
            else:
                hints.append(
                    "Note: This patient is in the late postpartum period "
                    "(>6 weeks after delivery)."
                )
        elif ctx.days_until_due <= 21:
            hints.append("Note: This patient is near their due date.")

    if not hints:
        if ctx.gestational_week and ctx.gestational_week >= 1:
            hints.append(
                f"Note: This patient is currently pregnant "
                f"(approximately {ctx.gestational_week} weeks)."
            )
        elif ctx.trimester:
            hints.append(
                f"Note: This patient is in the {ctx.trimester} trimester of pregnancy."
            )

    return "\n".join(hints)


# ─────────────────────────── BUILD ONCE ───────────────────────────
def build_rag(
    *,
    db_dir: str = DB_DIR,
    embedding_model: str = EMBEDDING_MODEL,
    gemini_model: str = GEMINI_MODEL,
    k: int = DEFAULT_K,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
):
    print(f"Vector DB path: {db_dir}", flush=True)
    print(f"Vector DB exists: {os.path.exists(db_dir)}", flush=True)
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
    vectordb = Chroma(persist_directory=db_dir, embedding_function=embeddings)
    try:
        print(f"Vector DB collection count: {vectordb._collection.count()}", flush=True)
    except Exception as exc:
        print(f"Vector DB collection count failed: {exc}", flush=True)

    retriever = vectordb.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"k": int(k), "score_threshold": float(score_threshold)},
    )

    chain = GeminiPromptChain(QA_PROMPT, model_name=gemini_model)
    return retriever, chain


# ─────────────────────────── CACHE + REWRITER ───────────────────────────
_RAG_CACHE: Dict[str, CachedEntry] = {}
_REWRITER  = HybridRewriter()
_SESSIONS  = SessionStore()


def hydrate_session_history(session_id: str, turns: List[dict]) -> int:
    """Load persisted chat turns into the in-memory resolver if empty."""
    return _SESSIONS.hydrate_if_empty(session_id, turns)


# ============================================================================
#  MAIN FUNCTION
# ============================================================================
def answer_question(
    question: str,
    retriever,
    chain,
    *,
    user_context: Optional[UserContext] = None,
    session_id: Optional[str] = None,
    use_cache: bool = True,
    debug: bool = False,
) -> RAGResult:

    original_q = (question or "").strip()
    request_started_at = time.time()

    _log_header(f"RAG PIPELINE -- \"{original_q[:80]}\"")

    if not original_q:
        print("  [!] Empty question received -- returning fallback", flush=True)
        _log_footer()
        return RAGResult(
            answer="I don't know based on the available data.",
            sources=[], latency_total=0.0, latency_retrieval=0.0, latency_llm=0.0,
        )

    # Inside answer_question(), insert this block:
 
    # ============ STAGE -1: INTENT CLASSIFICATION (NEW) ============
    _log_section("STAGE -1: INTENT CLASSIFICATION")
 
    intent_result = classify_intent(original_q)
    _log_kv("Intent", intent_result.intent.value)
    _log_kv("Confidence", f"{intent_result.confidence:.2f}")
    _log_kv("Reason", intent_result.reason)
    _log_kv("Path", intent_result.path_taken)
 
    # ── EMERGENCY: respond IMMEDIATELY, skip RAG ──
    if intent_result.intent == Intent.EMERGENCY:
        print("  [!!] EMERGENCY DETECTED — bypassing RAG", flush=True)
        _log_footer()
        return RAGResult(
            answer=build_emergency_response(original_q),
            sources=[],
            latency_total=round(time.time() - request_started_at, 2),
            latency_retrieval=0.0,
            latency_llm=0.0,
        )
 
    # ── GREETING: instant reply, skip RAG ──
    if intent_result.intent == Intent.GREETING:
        print("  → Greeting, skipping RAG", flush=True)
        _log_footer()
        return RAGResult(
            answer=build_greeting_response(),
            sources=[], latency_total=0.0,
            latency_retrieval=0.0, latency_llm=0.0,
        )
 
    # ── OFF_TOPIC: polite redirect, skip RAG ──
    if intent_result.intent == Intent.OFF_TOPIC:
        print("  → Off-topic, skipping RAG", flush=True)
        _log_footer()
        return RAGResult(
            answer=build_offtopic_response(original_q),
            sources=[], latency_total=0.0,
            latency_retrieval=0.0, latency_llm=0.0,
        )
 
    # ── TOO_VAGUE: reuse your existing fallback system! ──
    # THIS IS THE KEY INSIGHT — don't duplicate logic, REUSE fallback.py
    if intent_result.intent == Intent.TOO_VAGUE:
        print("  → Too vague, using fallback suggestions (no RAG)", flush=True)
        fb = build_fallback_response(
            question=original_q,
            trigger_reason="too_vague_intent",
            retrieved_docs=None,
            user_context=user_context,
            use_llm=True,
        )
        _log_footer()
        return RAGResult(
            answer=fb.to_answer_text(),
            sources=[],
            latency_total=round(time.time() - request_started_at, 2),
            latency_retrieval=0.0,
            latency_llm=(fb.latency_ms / 1000.0),
            suggestions=fb.suggestions,
        )
 
    # ── MEDICAL_QUERY: continue to existing pipeline (Stage 0 onward) ──
    print("  → Medical query, proceeding to RAG", flush=True)
 


    # ============ STAGE 0: SESSION CONTEXT RESOLUTION ============
    _log_section("STAGE 0: SESSION CONTEXT")

    effective_q = original_q
    resolution_needed = None
    resolution_reason = None
    resolved_query_str = None
    resolution_latency_ms = None

    if session_id:
        rq: ResolvedQuery = _SESSIONS.resolve_query(session_id, original_q)

        resolution_needed = rq.needed_resolution
        resolution_reason = rq.resolution_reason
        resolution_latency_ms = rq.llm_latency_ms

        _log_kv("Session ID", session_id[:16] + "...")
        _log_kv("Needed resolution?", "YES" if rq.needed_resolution else "NO")
        _log_kv("Reason", rq.resolution_reason)

        if rq.needed_resolution:
            effective_q = rq.resolved
            resolved_query_str = rq.resolved
            _log_kv("Original query", rq.original)
            _log_kv("Resolved query", rq.resolved)
            if rq.llm_latency_ms:
                _log_kv("Resolution latency", f"{rq.llm_latency_ms}ms")
        else:
            _log_kv("Query", original_q)
            print("  (query is self-contained, no resolution needed)", flush=True)
    else:
        print("  (no session_id — stateless mode)", flush=True)

    # ============ STAGE 1: REWRITE ============
    _log_section("STAGE 1: QUERY REWRITE")

    rr: RewriteResult = _REWRITER.rewrite(effective_q, ctx=user_context)
    retrieval_query = rr.rewritten.strip()

    _log_kv("Path taken", rr.path_taken)
    _log_kv("Effective question", effective_q)
    _log_kv("Rewritten query", retrieval_query)
    _log_kv("Query changed?", "YES" if retrieval_query.lower() != effective_q.lower() else "NO (unchanged)")
    _log_kv("Used user context?", rr.used_context)
    _log_kv("Reasons fired", ", ".join(rr.reasons))
    _log_kv("Divergence", f"{rr.rewrite_divergence:.2f}" if rr.rewrite_divergence is not None else "N/A")

    if rr.path_taken in ("llm", "llm_fallback_to_deterministic+ctx"):
        _log_kv("LLM rewrite latency", f"{rr.llm_latency_ms} ms")
        _log_kv("LLM raw response", rr.llm_raw_response)

    if rr.context_snapshot:
        print("    -- User Context --", flush=True)
        for k, v in rr.context_snapshot.items():
            if v is not None and v != 0 and v != "":
                _log_kv(k, v, indent=6)

    if not retrieval_query:
        print("  [!] Empty rewritten query -- returning fallback", flush=True)
        _log_footer()
        return RAGResult(
            answer="I don't know based on the available data.",
            sources=[], latency_total=0.0, latency_retrieval=0.0, latency_llm=0.0,
        )

    # ============ STAGE 2: CACHE CHECK ============
    _log_section("STAGE 2: CACHE CHECK")

    key = _cache_key(retrieval_query, user_context)
    if use_cache and key in _RAG_CACHE:
        entry = _RAG_CACHE[key]
        age_s = time.time() - entry.created_at
        if age_s <= CACHE_TTL_SECONDS:
            print(f"  CACHE HIT -- age: {age_s:.0f}s, TTL: {CACHE_TTL_SECONDS}s", flush=True)
            _log_kv("Answer (cached)", entry.result.answer[:150] + "...")
            _log_kv("Sources (cached)", entry.result.sources)
            if session_id:
                _SESSIONS.add_turn(session_id, "user", effective_q)
                _SESSIONS.add_turn(session_id, "assistant", entry.result.answer)
            _log_footer()
            return RAGResult(
                answer=entry.result.answer,
                sources=entry.result.sources,
                latency_total=0.0, latency_retrieval=0.0, latency_llm=0.0,
                used_cached=True,
                debug=entry.result.debug if debug else None,
                suggestions=entry.result.suggestions,
            )
        else:
            print(f"  CACHE EXPIRED -- age: {age_s:.0f}s > TTL: {CACHE_TTL_SECONDS}s", flush=True)
            _RAG_CACHE.pop(key, None)
    else:
        print("  CACHE MISS", flush=True)

    t0 = time.time()

    # ============ STAGE 3: RETRIEVAL ============
    _log_section("STAGE 3: MULTI-QUERY RETRIEVAL")

    retrieval_queries = generate_retrieval_queries(retrieval_query, original_q)
    print(f"  Retrieval queries ({len(retrieval_queries)}):", flush=True)
    for i, q in enumerate(retrieval_queries):
        print(f"    [{i+1}] \"{q}\"", flush=True)

    t_r0 = time.time()
    raw_docs = _retrieve_multi_query(retriever, retrieval_queries)
    t_retrieval = time.time() - t_r0
    raw_count = len(raw_docs)

    print(f"\n  Raw docs retrieved: {raw_count} (in {t_retrieval*1000:.0f}ms)", flush=True)

    # ============ STAGE 4: FILTERING ============
    _log_section("STAGE 4: DOCUMENT FILTERING")

    good_docs = []
    if raw_count == 0:
        print("  (no docs to filter -- retriever returned 0 results)", flush=True)
    else:
        for i, d in enumerate(raw_docs):
            source = d.metadata.get("source", "unknown") if hasattr(d, "metadata") else "unknown"
            content_len = len((d.page_content or "").strip())
            is_good, reason = _is_good_doc(d)

            status = "PASS" if is_good else "REJECT"
            preview = (d.page_content or "")[:60].replace("\n", " ").replace("\x00", "?")
            print(f"  [{i+1}] {status}", flush=True)
            _log_kv("Source", source[:100], indent=6)
            _log_kv("Content length", f"{content_len} chars", indent=6)
            if not is_good:
                _log_kv("Rejection reason", reason, indent=6)
            _log_kv("Preview", f"\"{preview}...\"", indent=6)

            if is_good:
                good_docs.append(d)

    docs = good_docs
    filtered_count = len(docs)

    print(f"\n  Filtering result: {raw_count} raw -> {filtered_count} passed", flush=True)
    if raw_count > 0 and filtered_count == 0:
        print("  [!!] ALL DOCS REJECTED -- your vector DB likely has data quality issues!", flush=True)
        print("  [!!] Check for binary files (.ppsx, .jpg, .png) stored as text chunks", flush=True)

    # ============ STAGE 5: RE-RANKING (with score tracking) ============
    _log_section("STAGE 5: RE-RANKING")

    top_rerank_score = 0.0
    if docs:
        combined_query = f"{original_q} {retrieval_query}"
        scored_docs = _rerank_docs(docs, combined_query, top_n=RERANK_TOP_N, return_scores=True)
        top_rerank_score = scored_docs[0][0] if scored_docs else 0.0
        docs = [doc for _, doc in scored_docs]

        print(f"  Re-ranked to top {len(docs)} docs", flush=True)
        _log_kv("Top re-rank score", f"{top_rerank_score:.3f} (threshold: {WEAK_DOC_RERANK_THRESHOLD})")
        for i, (score, d) in enumerate(scored_docs):
            source = d.metadata.get("source", "unknown") if hasattr(d, "metadata") else "unknown"
            authority = _get_source_authority(source)
            print(f"    [{i+1}] score={score:.3f} authority={authority:.2f}  {to_canonical_url(source)[:80]}", flush=True)
    else:
        print("  (no docs to re-rank)", flush=True)

    reranked_count = len(docs)

    context_hint = _build_context_hint(user_context)

    # ============ FALLBACK TRIGGER 1: NO DOCS ============
    if not docs:
        _log_section("SMART FALLBACK: NO DOCS")

        answer, suggestions, fb = _handle_smart_fallback(
            original_q, retrieval_query, user_context,
            trigger_reason="no_docs",
            retrieved_docs=raw_docs,  # pass raw docs for term extraction
        )

        print(f"  Trigger: no_docs", flush=True)
        print(f"  Suggestion source: {fb.suggestion_source}", flush=True)
        print(f"  Suggestions: {suggestions}", flush=True)
        _log_footer()

        dbg = None
        if debug:
            dbg = DebugInfo(
                resolution_needed=resolution_needed,
                resolution_reason=resolution_reason,
                resolved_query=resolved_query_str,
                resolution_latency_ms=resolution_latency_ms,
                path_taken=rr.path_taken,
                rewrite_original=rr.original,
                rewrite_query=rr.rewritten,
                rewrite_used_context=rr.used_context,
                rewrite_reasons=rr.reasons,
                rewrite_user_context=_ctx_to_dict(user_context),
                rewrite_divergence=rr.rewrite_divergence,
                llm_prompt=rr.llm_prompt,
                llm_raw_response=rr.llm_raw_response,
                llm_latency_ms=rr.llm_latency_ms,
                retrieval_queries=retrieval_queries,
                retrieved_raw_count=raw_count,
                retrieved_after_filter=filtered_count,
                retrieved_after_rerank=reranked_count,
                score_threshold=float(DEFAULT_SCORE_THRESHOLD),
                context_chars=0,
                context_preview="",
                context_full="",
                retrieval_utilization=0.0,
                context_hint=context_hint,
                finish_reason=None,
                answer_word_count=len(answer.split()),
                truncated=False,
                fallback_triggered=True,
                fallback_trigger_reason="no_docs",
                fallback_suggestions=suggestions,
                fallback_suggestion_source=fb.suggestion_source,
                fallback_latency_ms=fb.latency_ms,
            )

        res = RAGResult(
            answer=answer, sources=[],
            latency_total=round(time.time() - t0, 2),
            latency_retrieval=round(t_retrieval, 2),
            latency_llm=0.0,
            debug=dbg,
            suggestions=suggestions,
        )
        if use_cache:
            _trim_cache_if_needed(_RAG_CACHE)
            _RAG_CACHE[key] = CachedEntry(result=res, created_at=time.time())
        return res

    # ============ FALLBACK TRIGGER 2: WEAK DOCS ============
    if top_rerank_score < WEAK_DOC_RERANK_THRESHOLD:
        _log_section("SMART FALLBACK: WEAK DOCS")
        print(f"  Top score {top_rerank_score:.3f} < threshold {WEAK_DOC_RERANK_THRESHOLD}", flush=True)

        answer, suggestions, fb = _handle_smart_fallback(
            original_q, retrieval_query, user_context,
            trigger_reason="weak_docs",
            retrieved_docs=docs,
        )

        print(f"  Trigger: weak_docs", flush=True)
        print(f"  Suggestion source: {fb.suggestion_source}", flush=True)
        print(f"  Suggestions: {suggestions}", flush=True)
        _log_footer()

        dbg = None
        if debug:
            context_for_debug, _ = build_context(docs)
            dbg = DebugInfo(
                resolution_needed=resolution_needed,
                resolution_reason=resolution_reason,
                resolved_query=resolved_query_str,
                resolution_latency_ms=resolution_latency_ms,
                path_taken=rr.path_taken,
                rewrite_original=rr.original,
                rewrite_query=rr.rewritten,
                rewrite_used_context=rr.used_context,
                rewrite_reasons=rr.reasons,
                rewrite_user_context=_ctx_to_dict(user_context),
                rewrite_divergence=rr.rewrite_divergence,
                llm_prompt=rr.llm_prompt,
                llm_raw_response=rr.llm_raw_response,
                llm_latency_ms=rr.llm_latency_ms,
                retrieval_queries=retrieval_queries,
                retrieved_raw_count=raw_count,
                retrieved_after_filter=filtered_count,
                retrieved_after_rerank=reranked_count,
                score_threshold=float(DEFAULT_SCORE_THRESHOLD),
                context_chars=len(context_for_debug),
                context_preview=context_for_debug[:1500],
                context_full=context_for_debug,
                retrieval_utilization=round(len(context_for_debug) / MAX_CONTEXT_CHARS, 2),
                context_hint=context_hint,
                finish_reason=None,
                answer_word_count=len(answer.split()),
                truncated=False,
                fallback_triggered=True,
                fallback_trigger_reason=f"weak_docs(top_score={top_rerank_score:.3f})",
                fallback_suggestions=suggestions,
                fallback_suggestion_source=fb.suggestion_source,
                fallback_latency_ms=fb.latency_ms,
            )

        res = RAGResult(
            answer=answer, sources=[],
            latency_total=round(time.time() - t0, 2),
            latency_retrieval=round(t_retrieval, 2),
            latency_llm=0.0,
            debug=dbg,
            suggestions=suggestions,
        )
        if use_cache:
            _trim_cache_if_needed(_RAG_CACHE)
            _RAG_CACHE[key] = CachedEntry(result=res, created_at=time.time())
        return res

    # ============ STAGE 6: CONTEXT BUILDING ============
    _log_section("STAGE 6: CONTEXT BUILDING")

    context, urls = build_context(docs)
    display_urls = urls[:MAX_DISPLAY_SOURCES]

    _log_kv("Context length", f"{len(context)} / {MAX_CONTEXT_CHARS} chars")
    _log_kv("Utilization", f"{len(context) / MAX_CONTEXT_CHARS:.0%}")
    _log_kv("Source URLs", urls)
    _log_kv("Display URLs (user sees)", display_urls)

    if context_hint:
        print("    -- Context Hint (injected into LLM prompt) --", flush=True)
        for line in context_hint.splitlines():
            print(f"      {line}", flush=True)

    print("    -- Context Preview (first 500 chars) --", flush=True)
    for line in context[:500].splitlines():
        print(f"      {line}", flush=True)

    # ============ STAGE 7: LLM ANSWER ============
    _log_section("STAGE 7: LLM ANSWER GENERATION")

    t_l0 = time.time()
    raw_result = chain.invoke({
        "context":      context,
        "question":     effective_q,
        "context_hint": context_hint,
    })
    t_llm = time.time() - t_l0

    answer = getattr(raw_result, "content", None) or str(raw_result)
    answer = (answer or "").strip()

    finish_reason = None
    if hasattr(raw_result, "response_metadata"):
        finish_reason = raw_result.response_metadata.get("finish_reason")

    truncated = (finish_reason == "MAX_TOKENS")
    word_count = len(answer.split())

    _log_kv("LLM latency", f"{t_llm*1000:.0f}ms")
    _log_kv("Finish reason", finish_reason or "unknown")
    _log_kv("Truncated?", "[!!] YES -- ANSWER WAS CUT OFF!" if truncated else "No")
    _log_kv("Answer word count", word_count)
    _log_kv("Answer char count", len(answer))

    if truncated:
        print("    [!!] TRUNCATION DETECTED -- last 150 chars of answer:", flush=True)
        print(f"      \"{answer[-150:]}\"", flush=True)

    if not answer:
        answer = "I don't know based on the available data."
        print("  [!] LLM returned empty answer -- using fallback", flush=True)

    # ============ FALLBACK TRIGGER 3: LLM "I DON'T KNOW" ============
    is_idk_answer = (
        "i don't know" in answer.lower()
        or "i don't have" in answer.lower()
        or (word_count <= 12 and "available data" in answer.lower())
    )

    fallback_triggered = False
    suggestions = None
    fb_trigger_reason = None
    fb_suggestion_source = None
    fb_latency_ms = None

    if is_idk_answer:
        _log_section("SMART FALLBACK: LLM IDK")

        answer, suggestions, fb = _handle_smart_fallback(
            original_q, retrieval_query, user_context,
            trigger_reason="llm_idk",
            retrieved_docs=docs,
        )
        display_urls = []
        fallback_triggered = True
        fb_trigger_reason = "llm_idk"
        fb_suggestion_source = fb.suggestion_source
        fb_latency_ms = fb.latency_ms

        print(f"  Trigger: llm_idk", flush=True)
        print(f"  Suggestion source: {fb.suggestion_source}", flush=True)
        print(f"  Suggestions: {suggestions}", flush=True)
        print("  [!] LLM returned 'I don't know' -- replaced with smart fallback", flush=True)

    print("    -- Answer Preview (first 400 chars) --", flush=True)
    for line in answer[:400].splitlines():
        print(f"      {line}", flush=True)

    print(f"\n  Sources shown to user: {display_urls}", flush=True)

    # ============ STAGE 8: SESSION RECORDING ============
    if session_id:
        _SESSIONS.add_turn(session_id, "user", effective_q)
        _SESSIONS.add_turn(session_id, "assistant", answer)

    # ============ STAGE 9: PIPELINE SUMMARY ============
    _log_section("PIPELINE SUMMARY")
    total_ms = (time.time() - t0) * 1000
    _log_kv("Total latency", f"{total_ms:.0f}ms")
    _log_kv("Retrieval latency", f"{t_retrieval*1000:.0f}ms")
    _log_kv("LLM latency", f"{t_llm*1000:.0f}ms")
    _log_kv("Docs: raw->filter->rerank", f"{raw_count} -> {filtered_count} -> {reranked_count}")
    _log_kv("Context utilization", f"{len(context)/MAX_CONTEXT_CHARS:.0%}")
    _log_kv("Truncated?", "[!!] YES" if truncated else "No")
    _log_kv("Cached?", "No (fresh result)")
    _log_kv("Fallback triggered?", "YES" if fallback_triggered else "No")
    if fallback_triggered:
        _log_kv("Fallback reason", fb_trigger_reason)
        _log_kv("Suggestions", suggestions)
    if session_id:
        _log_kv("Session turns", len(_SESSIONS.get_or_create(session_id).history))
    _log_footer()

    dbg = None
    if debug:
        dbg = DebugInfo(
            resolution_needed=resolution_needed,
            resolution_reason=resolution_reason,
            resolved_query=resolved_query_str,
            resolution_latency_ms=resolution_latency_ms,
            path_taken=rr.path_taken,
            rewrite_original=rr.original,
            rewrite_query=rr.rewritten,
            rewrite_used_context=rr.used_context,
            rewrite_reasons=rr.reasons,
            rewrite_user_context=_ctx_to_dict(user_context),
            rewrite_divergence=rr.rewrite_divergence,
            llm_prompt=rr.llm_prompt,
            llm_raw_response=rr.llm_raw_response,
            llm_latency_ms=rr.llm_latency_ms,
            retrieval_queries=retrieval_queries,
            retrieved_raw_count=raw_count,
            retrieved_after_filter=filtered_count,
            retrieved_after_rerank=reranked_count,
            score_threshold=float(DEFAULT_SCORE_THRESHOLD),
            context_chars=len(context),
            context_preview=context[:1500],
            context_full=context,
            retrieval_utilization=round(len(context) / MAX_CONTEXT_CHARS, 2),
            context_hint=context_hint,
            finish_reason=finish_reason,
            answer_word_count=word_count,
            truncated=truncated,
            fallback_triggered=fallback_triggered,
            fallback_trigger_reason=fb_trigger_reason,
            fallback_suggestions=suggestions,
            fallback_suggestion_source=fb_suggestion_source,
            fallback_latency_ms=fb_latency_ms,
        )

    res = RAGResult(
        answer=answer,
        sources=display_urls,
        latency_total=round(time.time() - t0, 2),
        latency_retrieval=round(t_retrieval, 2),
        latency_llm=round(t_llm, 2),
        debug=dbg,
        suggestions=suggestions,
    )

    if use_cache:
        _trim_cache_if_needed(_RAG_CACHE)
        _RAG_CACHE[key] = CachedEntry(result=res, created_at=time.time())

    return res
