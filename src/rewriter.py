# rewriter.py
# ---------------------------------------------------------
# Hybrid Query Rewriter — v4
#
# Changes from v3:
#   1. Specificity allowlist — short clinical terms skip LLM rewrite
#   2. LLM rewrite validation — catches garbage, hallucinations, echoed prompts
#   3. Postpartum-specific expansions — no more "swelling in pregnancy" for postpartum users
#   4. Layered fallback — LLM fail → deterministic+ctx → deterministic → original
#   5. Rewrite divergence tracking — Levenshtein ratio in RewriteResult
#   6. Multi-query generation helper for retrieval
#   7. Improved _is_vague_query with domain-term awareness
# ---------------------------------------------------------

from __future__ import annotations

import os
import re
import time
import json
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from src.gemini_adapter import generate_text

logger = logging.getLogger(__name__)


# ─────────────────────────── DATA TYPES ───────────────────────────

@dataclass(frozen=True)
class UserContext:
    """
    Minimal structured patient context.
    Used for retrieval rewriting and LLM context hints.
    Never passed verbatim to the final answer LLM — only as a formatted hint.

    Value conventions:
      None / 0             → not provided, never injected
      days_until_due < 0   → postpartum (baby already born)
      days_until_due 0–21  → near due date (0 = due today)
      days_until_due > 21  → active pregnancy, no near-due phrase
    """
    age: Optional[int] = None
    gestational_week: Optional[int] = None
    trimester: Optional[str] = None        # "first" | "second" | "third"
    days_until_due: Optional[int] = None   # negative = postpartum

    has_hypertension: Optional[bool] = None
    bp_systolic: Optional[int] = None
    bp_diastolic: Optional[int] = None
    bp_date: Optional[str] = None          # ISO date string e.g. "2026-02-27"


@dataclass(frozen=True)
class RewriteResult:
    original: str           # unchanged user question — goes to the LLM answer step
    rewritten: str          # expanded query — goes to vector retriever ONLY
    used_context: bool      # True if UserContext contributed to the rewrite
    reasons: List[str]      # debug trail of what fired
    path_taken: str         # "deterministic" | "llm" | "deterministic+ctx"
    llm_prompt: Optional[str] = None          # the exact prompt sent to LLM rewriter
    llm_raw_response: Optional[str] = None    # raw text back from LLM rewriter
    context_snapshot: Optional[dict] = None   # serialised UserContext at rewrite time
    llm_latency_ms: Optional[int] = None      # ms spent in LLM rewrite call
    rewrite_divergence: Optional[float] = None  # 0.0–1.0 how different rewrite is from original


# ─────────────────────────── CONSTANTS ───────────────────────────

# Short queries that are already clinically specific — skip LLM rewriting
SPECIFIC_SHORT_QUERIES = {
    "hellp", "hellp syndrome", "eclampsia", "preeclampsia",
    "pre-eclampsia", "pre eclampsia",
    "magnesium sulfate", "magnesium sulphate", "labetalol",
    "nifedipine", "methyldopa", "hydralazine",
    "proteinuria", "gestational hypertension",
    "chronic hypertension", "superimposed preeclampsia",
    "postpartum preeclampsia", "postpartum eclampsia",
    "aspirin prophylaxis", "aspirin pregnancy",
    "uric acid pregnancy", "platelet count pregnancy",
    "liver enzymes pregnancy", "creatinine pregnancy",
    "antihypertensive pregnancy", "blood pressure monitoring",
    "24 hour urine", "protein creatinine ratio",
    "fetal growth restriction", "iugr", "placental abruption",
}

# Terms that should NEVER appear in a rewrite unless present in the original
HALLUCINATION_BLOCKLIST = [
    "diabetes", "gestational diabetes", "cancer", "hiv", "lupus",
    "thyroid", "asthma", "depression", "anxiety", "heart attack",
    "stroke",  # stroke is borderline — eclampsia can cause it, but the
               # rewriter shouldn't inject it unless the user mentioned it
]


# ─────────────────────────── HELPERS ───────────────────────────

def _normalize_trimester(t: Optional[str]) -> Optional[str]:
    if not t:
        return None
    s = t.strip().lower()
    if "first" in s or s == "1":
        return "first"
    if "second" in s or s == "2":
        return "second"
    if "third" in s or s == "3":
        return "third"
    return None


def _is_vague_query(text: str) -> bool:
    """
    True for short/vague queries that benefit from LLM expansion when context
    is present. Now respects the specificity allowlist.
    """
    t = (text or "").strip()
    if not t:
        return True

    # Check specificity allowlist — short but clinically precise queries
    t_lower = t.lower().strip().rstrip("?").strip()
    if t_lower in SPECIFIC_SHORT_QUERIES:
        return False

    tokens = re.findall(r"[a-zA-Z0-9']+", t_lower)
    if len(tokens) <= 3:
        return True
    if len(t) <= 22 and "?" not in t:
        return True
    return False


def _contains_any(text: str, keywords: List[str]) -> bool:
    tl = (text or "").lower()
    return any(k in tl for k in keywords)


def _levenshtein_ratio(s1: str, s2: str) -> float:
    """Normalized Levenshtein distance: 0.0 = identical, 1.0 = completely different."""
    if not s1 and not s2:
        return 0.0
    if not s1 or not s2:
        return 1.0
    s1, s2 = s1.lower().strip(), s2.lower().strip()
    if s1 == s2:
        return 0.0
    len1, len2 = len(s1), len(s2)
    # Simple implementation — fine for short strings
    matrix = [[0] * (len2 + 1) for _ in range(len1 + 1)]
    for i in range(len1 + 1):
        matrix[i][0] = i
    for j in range(len2 + 1):
        matrix[0][j] = j
    for i in range(1, len1 + 1):
        for j in range(1, len2 + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            matrix[i][j] = min(
                matrix[i - 1][j] + 1,
                matrix[i][j - 1] + 1,
                matrix[i - 1][j - 1] + cost,
            )
    return matrix[len1][len2] / max(len1, len2)


def _context_to_readable(ctx: UserContext) -> str:
    """
    Convert UserContext into a clean English summary for the LLM rewrite prompt.
    Only includes fields that are actually set and clinically meaningful.
    """
    parts: List[str] = []

    if isinstance(ctx.age, int) and ctx.age > 0:
        parts.append(f"Patient age: {ctx.age} years old")

    if isinstance(ctx.days_until_due, int):
        if ctx.days_until_due < 0:
            days_pp = abs(ctx.days_until_due)
            weeks_pp = days_pp // 7
            if days_pp <= 42:
                parts.append(
                    f"Postpartum status: {days_pp} days ({weeks_pp} weeks) after delivery "
                    f"(early postpartum period)"
                )
            else:
                parts.append(
                    f"Postpartum status: {days_pp} days ({weeks_pp} weeks) after delivery"
                )
        elif ctx.days_until_due == 0:
            parts.append("Due date: today (due date reached)")
        elif ctx.days_until_due <= 21:
            parts.append(
                f"Pregnancy: {ctx.days_until_due} days until due date (near due date)"
            )
        else:
            if isinstance(ctx.gestational_week, int) and 1 <= ctx.gestational_week <= 45:
                parts.append(f"Gestational age: {ctx.gestational_week} weeks pregnant")
            if ctx.trimester:
                t = _normalize_trimester(ctx.trimester)
                if t:
                    parts.append(f"Trimester: {t}")

    elif isinstance(ctx.gestational_week, int) and 1 <= ctx.gestational_week <= 45:
        parts.append(f"Gestational age: {ctx.gestational_week} weeks pregnant")
        if ctx.trimester:
            t = _normalize_trimester(ctx.trimester)
            if t:
                parts.append(f"Trimester: {t}")

    if (
        isinstance(ctx.bp_systolic, int) and ctx.bp_systolic > 0
        and isinstance(ctx.bp_diastolic, int) and ctx.bp_diastolic > 0
    ):
        severity = ""
        if ctx.bp_systolic >= 160 or ctx.bp_diastolic >= 110:
            severity = " (SEVERE-RANGE hypertension)"
        elif ctx.bp_systolic >= 140 or ctx.bp_diastolic >= 90:
            severity = " (meets hypertension threshold)"
        parts.append(
            f"Blood pressure: {ctx.bp_systolic}/{ctx.bp_diastolic} mmHg{severity}"
        )

    if ctx.has_hypertension is True:
        parts.append("Known hypertension: yes")

    return "\n".join(parts) if parts else "No specific clinical context available."


def _format_context_terms(ctx: Optional[UserContext]) -> Tuple[str, List[str]]:
    """
    Deterministic fallback context phrase builder.
    Used when LLM rewrite is skipped (specific queries with context).
    """
    if not ctx:
        return "", []

    parts: List[str] = []
    reasons: List[str] = []

    trimester = _normalize_trimester(ctx.trimester)
    if trimester:
        parts.append(f"{trimester} trimester")
        reasons.append(f"trimester={trimester}")

    if isinstance(ctx.gestational_week, int) and 1 <= ctx.gestational_week <= 45:
        parts.append(f"{ctx.gestational_week} weeks pregnant")
        reasons.append(f"gestational_week={ctx.gestational_week}")

    if isinstance(ctx.days_until_due, int):
        if ctx.days_until_due < 0:
            days_pp = abs(ctx.days_until_due)
            if days_pp <= 42:
                parts.append("postpartum period")
                reasons.append(
                    f"days_until_due={ctx.days_until_due} (early postpartum ≤6 wks)"
                )
            else:
                parts.append("after delivery")
                reasons.append(
                    f"days_until_due={ctx.days_until_due} (late postpartum >6 wks)"
                )
        elif ctx.days_until_due <= 21:
            parts.append("near due date")
            reasons.append(
                f"days_until_due={ctx.days_until_due} (near due date)"
            )

    if (
        isinstance(ctx.bp_systolic, int) and ctx.bp_diastolic
        and ctx.bp_systolic > 0 and ctx.bp_diastolic > 0
    ):
        parts.append(f"blood pressure {ctx.bp_systolic}/{ctx.bp_diastolic}")
        reasons.append("bp_present")

    return " ".join(parts).strip(), reasons


def _is_postpartum(ctx: Optional[UserContext]) -> bool:
    """Check if patient is in postpartum period."""
    return (
        ctx is not None
        and isinstance(ctx.days_until_due, int)
        and ctx.days_until_due < 0
    )


# ─────────────────────────── LLM REWRITE VALIDATION ───────────────────────────

def _validate_llm_rewrite(
    original: str,
    rewritten: str,
    ctx: UserContext,
) -> Tuple[bool, str]:
    """
    Validate LLM rewrite output for quality and safety.
    Returns (is_valid, reason).
    """
    if not rewritten or not rewritten.strip():
        return False, "empty"

    rewritten = rewritten.strip()

    if len(rewritten) > 200:
        return False, "too_long"
    if len(rewritten) < 5:
        return False, "too_short"

    # Detect garbage: all numbers, single word, repetition
    tokens = re.findall(r"[a-zA-Z]+", rewritten.lower())
    if len(tokens) < 2:
        return False, "too_few_real_words"

    # Detect if LLM echoed system prompt or instructions
    prompt_leaks = [
        "rewritten retrieval query",
        "rules:",
        "your job:",
        "output only",
        "no explanation",
    ]
    rw_lower = rewritten.lower()
    for leak in prompt_leaks:
        if leak in rw_lower:
            return False, f"echoed_prompt:{leak}"

    # Detect hallucinated conditions not in original or context
    orig_lower = original.lower()
    for term in HALLUCINATION_BLOCKLIST:
        if term in rw_lower and term not in orig_lower:
            return False, f"hallucinated_term:{term}"

    # Postpartum safety: rewrite must not say "during pregnancy" if patient is postpartum
    if _is_postpartum(ctx) and "during pregnancy" in rw_lower:
        return False, "postpartum_but_says_pregnancy"

    # Detect excessive repetition (same word 3+ times)
    word_counts: Dict[str, int] = {}
    for tok in tokens:
        if len(tok) > 3:
            word_counts[tok] = word_counts.get(tok, 0) + 1
    for word, count in word_counts.items():
        if count >= 3:
            return False, f"repetitive_word:{word}"

    return True, "ok"


# ─────────────────────────── LLM REWRITER ───────────────────────────

LLM_REWRITE_SYSTEM_PROMPT = """You are a medical search query optimiser for a RAG system \
specialising in hypertensive disorders of pregnancy (HDP).

Your job: rewrite a patient's short or vague question into a precise, \
unambiguous retrieval query that will surface the most relevant medical documents.

Rules:
1. Output ONLY the rewritten query. No explanation, no preamble, no quotes.
2. The rewritten query must be a single line of plain English (no bullet points).
3. Incorporate ALL relevant clinical context provided — gestational week, \
blood pressure values, postpartum status — when they are medically relevant \
to the question.
4. If blood pressure is in SEVERE-RANGE (≥160 systolic OR ≥110 diastolic), \
ALWAYS include "severe hypertension" and "warning signs" in the rewrite.
5. If the patient is postpartum, NEVER use "during pregnancy" — \
use "postpartum" or "after delivery" instead.
6. Include the word "preeclampsia" when the symptoms or BP values suggest it.
7. Keep the rewrite under 25 words.
8. Preserve the original clinical intent — do not change what the patient asked.
9. Do NOT introduce medical conditions the patient did not mention or that are not \
directly implied by their symptoms and context (e.g., do not add "diabetes" or "lupus")."""

LLM_REWRITE_USER_TEMPLATE = """Patient clinical context:
{context_summary}

Patient question:
{question}

Rewritten retrieval query:"""


def _llm_rewrite(
    question: str,
    ctx: UserContext,
    gemini_model_name: str = "models/gemini-2.5-flash",
    timeout: int = 8,
) -> Tuple[str, str, str, int]:
    """
    Call Gemini to produce a rewritten retrieval query.

    Returns:
        (rewritten_query, full_prompt, raw_llm_response, latency_ms)

    Falls back to the original question on any error — never raises.
    """
    context_summary = _context_to_readable(ctx)
    user_prompt = LLM_REWRITE_USER_TEMPLATE.format(
        context_summary=context_summary,
        question=question,
    )
    full_prompt = f"[SYSTEM]\n{LLM_REWRITE_SYSTEM_PROMPT}\n\n[USER]\n{user_prompt}"

    t0 = time.time()
    try:
        response = generate_text(
            user_prompt,
            model_name=gemini_model_name,
            system_instruction=LLM_REWRITE_SYSTEM_PROMPT,
            temperature=0.0,
            max_output_tokens=60,
            timeout=timeout,
        )
        raw = (response.content or "").strip()

        # Check for truncation
        try:
            candidates = getattr(response, "candidates", None)
            if candidates and len(candidates) > 0:
                finish = getattr(candidates[0], "finish_reason", None)
                if finish and str(finish) == "MAX_TOKENS":
                    logger.warning("Rewrite LLM hit token limit — output may be truncated.")
        except Exception:
            pass

        # Safety: if LLM returned multiple lines, take just the first
        rewritten = raw.splitlines()[0].strip() if raw else ""
        if not rewritten:
            rewritten = question
        latency_ms = int((time.time() - t0) * 1000)
        return rewritten, full_prompt, raw, latency_ms

    except Exception as exc:
        logger.warning("LLM rewriter failed (%s) — falling back to original.", exc)
        latency_ms = int((time.time() - t0) * 1000)
        return question, full_prompt, f"ERROR: {exc}", latency_ms


# ─────────────────────────── DETERMINISTIC REWRITER ───────────────────────────

class DeterministicRewriter:
    """
    Fast, rule-based rewriter for queries without user context.
    No LLM calls, no latency.
    """

    BASE_EXPANSIONS: Dict[str, str] = {
        "swelling":    "swelling in pregnancy",
        "edema":       "edema in pregnancy",
        "headache":    "headache in pregnancy",
        "vomiting":    "vomiting in pregnancy",
        "nausea":      "nausea in pregnancy",
        "vision":      "vision changes in pregnancy",
        "blurry":      "blurred vision in pregnancy",
        "floaters":    "visual floaters in pregnancy",
        "seizure":     "seizures during pregnancy",
        "seizures":    "seizures during pregnancy",
        "protein":     "protein in urine during pregnancy",
        "proteinuria": "proteinuria in pregnancy",
        "pressure":    "high blood pressure in pregnancy",
        "bp":          "high blood pressure in pregnancy",
        "pain":        "abdominal pain in pregnancy",
        "cramps":      "abdominal cramping in pregnancy",
        "breathing":   "difficulty breathing in pregnancy",
        "shortness":   "shortness of breath in pregnancy",
        "weight":      "sudden weight gain in pregnancy",
        "dizziness":   "dizziness in pregnancy",
        "fatigue":     "fatigue in pregnancy",
        "confusion":   "confusion during pregnancy",
        "bleeding":    "vaginal bleeding in pregnancy",
    }

    # Postpartum-specific expansions — used when context indicates postpartum
    POSTPARTUM_EXPANSIONS: Dict[str, str] = {
        "swelling":    "swelling after delivery postpartum preeclampsia",
        "edema":       "edema postpartum after delivery",
        "headache":    "headache postpartum preeclampsia after delivery",
        "vomiting":    "vomiting postpartum after delivery",
        "nausea":      "nausea postpartum after delivery",
        "vision":      "vision changes postpartum preeclampsia",
        "blurry":      "blurred vision postpartum preeclampsia",
        "floaters":    "visual floaters postpartum preeclampsia",
        "seizure":     "seizures postpartum eclampsia after delivery",
        "seizures":    "seizures postpartum eclampsia after delivery",
        "protein":     "protein in urine postpartum preeclampsia",
        "proteinuria": "proteinuria postpartum preeclampsia",
        "pressure":    "high blood pressure postpartum hypertension",
        "bp":          "high blood pressure postpartum hypertension",
        "pain":        "abdominal pain postpartum after delivery",
        "cramps":      "abdominal cramping postpartum",
        "breathing":   "difficulty breathing postpartum",
        "shortness":   "shortness of breath postpartum",
        "weight":      "sudden weight gain postpartum preeclampsia",
        "dizziness":   "dizziness postpartum after delivery",
        "fatigue":     "fatigue postpartum after delivery",
        "confusion":   "confusion postpartum preeclampsia",
        "bleeding":    "vaginal bleeding postpartum after delivery",
    }

    ALREADY_SPECIFIC: List[str] = [
        "pregnancy", "pregnant",
        "postpartum", "after delivery", "postnatal",
        "preeclampsia", "eclampsia", "hellp",
        "gestational", "hypertension",
        "high blood pressure", "blood pressure",
        "due date", "trimester", "weeks",
    ]

    RED_FLAG_SYMPTOMS: List[str] = [
        "severe headache",
        "vision", "blurry", "spots", "floaters",
        "seizure",
        "chest pain",
        "shortness of breath",
        "upper right", "right upper", "ruq",
        "epigastric",
        "sudden weight",
    ]

    def rewrite_no_context(
        self,
        question: str,
        *,
        postpartum: bool = False,
    ) -> RewriteResult:
        """
        Pure deterministic rewrite — no user context, no LLM.
        If postpartum=True, uses postpartum-specific expansions.
        """
        original = (question or "").strip()
        if not original:
            return RewriteResult(
                original="", rewritten="", used_context=False,
                reasons=["empty_question"], path_taken="deterministic",
            )

        q_lower = original.lower()
        tokens  = re.findall(r"[a-zA-Z0-9']+", q_lower)
        already_specific = _contains_any(q_lower, self.ALREADY_SPECIFIC)

        # Choose expansion dictionary based on postpartum status
        expansions = self.POSTPARTUM_EXPANSIONS if postpartum else self.BASE_EXPANSIONS
        context_suffix = " postpartum after delivery" if postpartum else " in pregnancy"

        rewritten = original
        reasons: List[str] = []

        # Step 1: Force-expand single/two-token queries
        if len(tokens) <= 2 and not already_specific:
            if len(tokens) == 1 and tokens[0] in expansions:
                rewritten = expansions[tokens[0]]
            else:
                rewritten = f"{original}{context_suffix}"
            reasons.append("short_query_expansion")
            if postpartum:
                reasons.append("postpartum_expansion")

        # Step 2: Expand vague longer queries
        elif not already_specific and _is_vague_query(original):
            if postpartum:
                rewritten = f"{original} postpartum after delivery"
            else:
                rewritten = f"{original} during pregnancy"
            reasons.append("vague_query_expansion")
            if postpartum:
                reasons.append("postpartum_expansion")

        # Step 3: Red-flag safety framing
        combined_red_flag = "swelling" in q_lower and (
            "headache" in q_lower or "vision" in q_lower
        )
        has_red_flag = (
            _contains_any(q_lower, self.RED_FLAG_SYMPTOMS) or combined_red_flag
        )
        if has_red_flag:
            rewritten = f"{rewritten} warning signs preeclampsia"
            reasons.append("red_flag_framing")

        rewritten = rewritten.strip()
        reasons.append("rewritten" if rewritten != original else "no_change")

        return RewriteResult(
            original=original,
            rewritten=rewritten,
            used_context=postpartum,
            reasons=reasons,
            path_taken="deterministic",
            context_snapshot=None,
            rewrite_divergence=_levenshtein_ratio(original, rewritten),
        )


# ─────────────────────────── MULTI-QUERY GENERATION ───────────────────────────

def generate_retrieval_queries(
    rewritten: str,
    original: str,
    *,
    max_queries: int = 3,
) -> List[str]:
    """
    Generate 2-3 retrieval query variants for better recall.
    Called by chat_core before retrieval.
    """
    queries = [rewritten]

    # Add a clinical variant if not already clinical
    rw_lower = rewritten.lower()
    if "preeclampsia" not in rw_lower and "eclampsia" not in rw_lower:
        queries.append(f"{rewritten} preeclampsia hypertension")

    # Add original only when it is meaningfully different and not too vague.
    # This avoids polluting retrieval with queries like "should i worry?"
    if _levenshtein_ratio(rewritten, original) > 0.3 and not _is_vague_query(original):
        queries.append(original)

    return queries[:max_queries]


# ─────────────────────────── HYBRID REWRITER ───────────────────────────

class HybridRewriter:
    """
    Main rewriter used by chat_core.

    Decision logic:
      ┌──────────────────────────────────────────────────────────┐
      │ ctx is None                                              │
      │   → DeterministicRewriter.rewrite_no_context()          │
      │     path_taken = "deterministic"                        │
      ├──────────────────────────────────────────────────────────┤
      │ ctx present AND query is short/vague (≤3 tokens or ≤22ch)│
      │ AND query not in SPECIFIC_SHORT_QUERIES                 │
      │   → _llm_rewrite() with full context summary            │
      │   → if LLM fails validation → deterministic+ctx fallback│
      │     path_taken = "llm"                                  │
      ├──────────────────────────────────────────────────────────┤
      │ ctx present AND query is already specific                │
      │   → deterministic rules + append ctx terms              │
      │     path_taken = "deterministic+ctx"                    │
      └──────────────────────────────────────────────────────────┘
    """

    def __init__(
        self,
        gemini_model_name: str = "models/gemini-2.5-flash",
        llm_timeout: int = 8,
    ):
        self._det = DeterministicRewriter()
        self._gemini_model = gemini_model_name
        self._llm_timeout = llm_timeout

    def rewrite(
        self,
        question: str,
        ctx: Optional[UserContext] = None,
    ) -> RewriteResult:

        original = (question or "").strip()
        if not original:
            return RewriteResult(
                original="", rewritten="", used_context=False,
                reasons=["empty_question"], path_taken="deterministic",
            )

        postpartum = _is_postpartum(ctx)

        # ── No context → pure deterministic ───────────────────────────
        if ctx is None:
            return self._det.rewrite_no_context(original)

        # ── Context present ───────────────────────────────────────────
        ctx_dict = {
            "age": ctx.age,
            "gestational_week": ctx.gestational_week,
            "trimester": ctx.trimester,
            "days_until_due": ctx.days_until_due,
            "has_hypertension": ctx.has_hypertension,
            "bp_systolic": ctx.bp_systolic,
            "bp_diastolic": ctx.bp_diastolic,
            "bp_date": ctx.bp_date,
        }

        query_is_vague = _is_vague_query(original)

        if query_is_vague:
            # ── LLM path ──────────────────────────────────────────────
            rewritten, llm_prompt, llm_raw, llm_ms = _llm_rewrite(
                original, ctx,
                gemini_model_name=self._gemini_model,
                timeout=self._llm_timeout,
            )

            # ── Validate LLM output ──────────────────────────────────
            is_valid, validation_reason = _validate_llm_rewrite(original, rewritten, ctx)

            if not is_valid:
                # Layered fallback: try deterministic+ctx before giving up
                logger.warning(
                    "LLM rewrite failed validation (%s). "
                    "Falling back to deterministic+ctx.",
                    validation_reason,
                )
                fallback = self._deterministic_with_context(original, ctx, ctx_dict, postpartum)
                # Preserve LLM debug info even on fallback
                return RewriteResult(
                    original=fallback.original,
                    rewritten=fallback.rewritten,
                    used_context=fallback.used_context,
                    reasons=[f"llm_validation_failed:{validation_reason}"] + fallback.reasons,
                    path_taken="llm_fallback_to_deterministic+ctx",
                    llm_prompt=llm_prompt,
                    llm_raw_response=llm_raw,
                    context_snapshot=ctx_dict,
                    llm_latency_ms=llm_ms,
                    rewrite_divergence=_levenshtein_ratio(original, fallback.rewritten),
                )

            reasons = ["llm_rewrite"]

            # Still apply red-flag framing on top of LLM rewrite if needed
            q_lower = original.lower()
            combined_red_flag = "swelling" in q_lower and (
                "headache" in q_lower or "vision" in q_lower
            )
            has_red_flag = (
                _contains_any(q_lower, self._det.RED_FLAG_SYMPTOMS) or combined_red_flag
            )
            if has_red_flag and "preeclampsia" not in rewritten.lower():
                rewritten = f"{rewritten} warning signs preeclampsia"
                reasons.append("red_flag_framing_added_post_llm")

            return RewriteResult(
                original=original,
                rewritten=rewritten.strip(),
                used_context=True,
                reasons=reasons,
                path_taken="llm",
                llm_prompt=llm_prompt,
                llm_raw_response=llm_raw,
                context_snapshot=ctx_dict,
                llm_latency_ms=llm_ms,
                rewrite_divergence=_levenshtein_ratio(original, rewritten),
            )

        else:
            # ── Deterministic + context append path ──────────────────
            return self._deterministic_with_context(original, ctx, ctx_dict, postpartum)

    def _deterministic_with_context(
        self,
        original: str,
        ctx: UserContext,
        ctx_dict: dict,
        postpartum: bool,
    ) -> RewriteResult:
        """Deterministic rewrite with context terms appended."""
        base_result = self._det.rewrite_no_context(original, postpartum=postpartum)
        ctx_terms, ctx_reasons = _format_context_terms(ctx)

        rewritten = base_result.rewritten
        reasons   = list(base_result.reasons)

        if ctx_terms:
            is_postpartum_ctx = (
                "postpartum period" in ctx_terms
                or "after delivery" in ctx_terms
            )
            if is_postpartum_ctx:
                q_lower = original.lower()
                combined_red_flag = "swelling" in q_lower and (
                    "headache" in q_lower or "vision" in q_lower
                )
                has_red_flag = (
                    _contains_any(q_lower, self._det.RED_FLAG_SYMPTOMS)
                    or combined_red_flag
                )
                base = f"{original} {ctx_terms}".strip()
                rewritten = (
                    f"{base} warning signs preeclampsia"
                    if has_red_flag
                    else base
                )
                reasons = ["postpartum_rebuild"] + ctx_reasons
            else:
                rewritten = f"{rewritten} {ctx_terms}".strip()
                reasons.extend(ctx_reasons)

        return RewriteResult(
            original=original,
            rewritten=rewritten.strip(),
            used_context=bool(ctx_terms),
            reasons=reasons,
            path_taken="deterministic+ctx",
            context_snapshot=ctx_dict,
            rewrite_divergence=_levenshtein_ratio(original, rewritten),
        )
