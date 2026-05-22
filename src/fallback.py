# fallback.py
# ---------------------------------------------------------
# Smart Fallback System
#
# Replaces the static "I don't know" response with:
#   1. A helpful, context-aware message
#   2. 3–5 suggested alternative queries
#
# Suggestion sources (in priority order):
#   1. Retrieved doc terms — if we got docs but they were weak
#   2. Query intent expansion — causes, symptoms, treatment, risk
#   3. Domain keyword mapping — symptom → related clinical queries
#   4. LLM-powered generation — for very vague queries (optional)
#
# Design constraints:
#   - Zero added latency for rule-based path
#   - LLM path only fires when rule-based yields < 3 suggestions
#   - Suggestions are always safe, general, and medically relevant
#   - Never hallucinates specific diagnoses or treatment plans
# ---------------------------------------------------------

from __future__ import annotations

import os
import re
import time
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from src.gemini_adapter import generate_text

logger = logging.getLogger(__name__)


# ─────────────────────────── DATA TYPES ───────────────────────────

@dataclass(frozen=True)
class FallbackResult:
    """Structured fallback output consumed by chat_core."""
    message: str                    # human-readable fallback answer
    suggestions: List[str]          # 3–5 alternative queries
    trigger_reason: str             # why fallback fired
    suggestion_source: str          # "rule_based" | "doc_terms" | "llm"
    latency_ms: int = 0            # only > 0 if LLM was used

    def to_answer_text(self) -> str:
        """Format as the plain-text answer string for RAGResult."""
        lines = [self.message]
        if self.suggestions:
            lines.append("\nTry one of these:\n")
        for s in self.suggestions:
            lines.append(f"  - {s}")
        lines.append("\nIf symptoms feel serious, get medical help now.")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """Structured JSON representation."""
        return {
            "answer": self.message,
            "suggestions": self.suggestions,
            "trigger_reason": self.trigger_reason,
            "suggestion_source": self.suggestion_source,
        }


# ─────────────────────────── CONSTANTS ───────────────────────────

# Minimum number of rule-based suggestions before we consider LLM
MIN_RULE_SUGGESTIONS = 3

# Maximum suggestions returned
MAX_SUGGESTIONS = 5

# Intent expansion axes — each maps to a query suffix pattern
INTENT_AXES = [
    ("causes",     "what causes {topic}"),
    ("symptoms",   "symptoms of {topic}"),
    ("treatment",  "how is {topic} treated"),
    ("risks",      "risk factors for {topic}"),
    ("warning",    "warning signs of {topic}"),
    ("management", "how to manage {topic}"),
    ("diagnosis",  "how is {topic} diagnosed"),
    ("prevention", "how to prevent {topic}"),
]

# Keyword → related clinical queries mapping
# Organised by symptom/topic clusters users commonly ask about
SYMPTOM_QUERY_MAP: Dict[str, List[str]] = {
    # Headache cluster
    "headache": [
        "What are warning signs of headache during pregnancy?",
        "Is headache related to high blood pressure in pregnancy?",
        "When should I worry about headaches during pregnancy?",
        "Headache as a symptom of preeclampsia",
        "How is headache treated in pregnancy with hypertension?",
    ],
    "migraine": [
        "Migraine versus preeclampsia headache",
        "When is a headache dangerous during pregnancy?",
        "Headache with high blood pressure in pregnancy",
    ],
    # Blood pressure cluster
    "blood pressure": [
        "What is considered high blood pressure during pregnancy?",
        "How is high blood pressure managed in pregnancy?",
        "Blood pressure monitoring during pregnancy",
        "When does high blood pressure become dangerous in pregnancy?",
        "Severe hypertension warning signs in pregnancy",
    ],
    "hypertension": [
        "Types of hypertension in pregnancy",
        "Gestational hypertension versus preeclampsia",
        "How is hypertension treated during pregnancy?",
        "Blood pressure monitoring schedule in pregnancy",
    ],
    "bp": [
        "What blood pressure levels are dangerous in pregnancy?",
        "How often should blood pressure be checked during pregnancy?",
        "Severe-range blood pressure in pregnancy",
    ],
    # Swelling / edema cluster
    "swelling": [
        "When is swelling dangerous during pregnancy?",
        "Swelling as a sign of preeclampsia",
        "Normal versus abnormal swelling in pregnancy",
        "Sudden swelling in hands and face during pregnancy",
    ],
    "edema": [
        "Edema and preeclampsia warning signs",
        "When is edema a concern during pregnancy?",
        "Difference between normal edema and preeclampsia",
    ],
    # Vision cluster
    "vision": [
        "Vision changes as a warning sign of preeclampsia",
        "Blurred vision during pregnancy causes",
        "When are vision changes dangerous in pregnancy?",
        "Visual disturbances and high blood pressure in pregnancy",
    ],
    "blurry": [
        "Blurred vision during pregnancy warning signs",
        "Vision changes and preeclampsia",
        "When to seek help for blurry vision in pregnancy",
    ],
    # Seizure cluster
    "seizure": [
        "What causes seizures during pregnancy?",
        "Eclampsia signs and symptoms",
        "How to prevent eclampsia seizures",
        "Emergency treatment for seizures in pregnancy",
    ],
    # Protein / urine cluster
    "protein": [
        "What does protein in urine mean during pregnancy?",
        "Proteinuria and preeclampsia diagnosis",
        "How is proteinuria tested in pregnancy?",
    ],
    "proteinuria": [
        "Proteinuria levels in preeclampsia diagnosis",
        "Protein creatinine ratio in pregnancy",
        "24-hour urine test for preeclampsia",
    ],
    # Pain cluster
    "pain": [
        "Upper abdominal pain in pregnancy warning signs",
        "Epigastric pain and HELLP syndrome",
        "When is abdominal pain dangerous during pregnancy?",
    ],
    # Preeclampsia direct
    "preeclampsia": [
        "What are early signs of preeclampsia?",
        "Risk factors for preeclampsia",
        "How is preeclampsia diagnosed?",
        "Preeclampsia treatment and management",
        "Can preeclampsia happen after delivery?",
    ],
    # Postpartum cluster
    "postpartum": [
        "Can preeclampsia develop after delivery?",
        "Postpartum hypertension warning signs",
        "Blood pressure monitoring after delivery",
        "Postpartum preeclampsia symptoms",
        "When to seek help for symptoms after delivery",
    ],
    # Medication cluster
    "medication": [
        "What medications are safe for blood pressure in pregnancy?",
        "Aspirin for preeclampsia prevention",
        "Magnesium sulfate use in pregnancy",
    ],
    "aspirin": [
        "Aspirin for preeclampsia prevention",
        "When to start aspirin in pregnancy",
        "Low-dose aspirin in pregnancy guidelines",
    ],
    # HELLP cluster
    "hellp": [
        "Signs and symptoms of HELLP syndrome",
        "HELLP syndrome diagnosis criteria",
        "How is HELLP syndrome treated?",
        "HELLP syndrome versus preeclampsia",
    ],
    # Delivery / labor cluster
    "delivery": [
        "When is early delivery recommended for preeclampsia?",
        "Induction of labor for hypertension in pregnancy",
        "Postpartum blood pressure monitoring",
    ],
    # General / catch-all
    "pregnancy": [
        "Preeclampsia symptoms and warning signs",
        "When to call your doctor during pregnancy",
        "Blood pressure monitoring during pregnancy",
        "Risk factors for hypertensive disorders in pregnancy",
    ],
}

# Postpartum-specific suggestion overrides
POSTPARTUM_SUGGESTIONS = [
    "Can preeclampsia develop after delivery?",
    "Postpartum preeclampsia warning signs",
    "How long should blood pressure be monitored after delivery?",
    "Headache after delivery — when to worry",
    "Swelling after delivery and postpartum preeclampsia",
]

# General safe fallback suggestions (last resort)
GENERAL_FALLBACK_SUGGESTIONS = [
    "What are the warning signs of preeclampsia?",
    "When should I call my doctor in pregnancy?",
    "How do doctors treat high blood pressure in pregnancy?",
    "What is HELLP syndrome?",
    "What raises the risk of preeclampsia?",
]


# ─────────────────────────── HELPERS ───────────────────────────

def _extract_query_keywords(question: str) -> Set[str]:
    """Extract meaningful keywords from a user question."""
    q_lower = question.lower().strip()
    # Remove common question words
    noise = {
        "what", "when", "how", "why", "where", "which", "who",
        "is", "are", "do", "does", "can", "could", "should", "would",
        "will", "the", "a", "an", "my", "i", "me", "and", "or",
        "in", "of", "for", "to", "it", "about", "with", "from",
        "have", "has", "had", "been", "being", "was", "were",
        "this", "that", "these", "those", "very", "just", "also",
        "if", "but", "not", "so", "too", "much", "many", "some",
    }
    tokens = set(re.findall(r"[a-z]{3,}", q_lower))
    return tokens - noise


def _extract_doc_terms(docs) -> Set[str]:
    """Extract key medical terms from retrieved (but weak) documents."""
    if not docs:
        return set()

    # Medical terms worth extracting from doc content
    medical_markers = {
        "preeclampsia", "eclampsia", "hellp", "hypertension",
        "blood pressure", "proteinuria", "edema", "swelling",
        "headache", "seizure", "magnesium", "labetalol",
        "nifedipine", "aspirin", "placenta", "abruption",
        "postpartum", "gestational", "trimester", "delivery",
        "systolic", "diastolic", "liver", "platelet",
        "creatinine", "antihypertensive", "induction",
        "cesarean", "fetal", "monitoring",
    }

    found_terms: Set[str] = set()
    for doc in docs[:5]:  # Only scan top 5
        text = (getattr(doc, "page_content", "") or "").lower()
        for term in medical_markers:
            if term in text:
                found_terms.add(term)

    return found_terms


def _detect_postpartum_context(question: str, user_context=None) -> bool:
    """Check if the query or user context indicates postpartum."""
    if user_context is not None:
        days = getattr(user_context, "days_until_due", None)
        if isinstance(days, int) and days < 0:
            return True

    q_lower = question.lower()
    postpartum_signals = [
        "postpartum", "after delivery", "after birth",
        "postnatal", "after baby", "post partum",
        "after giving birth", "pp ",
    ]
    return any(signal in q_lower for signal in postpartum_signals)


def _deduplicate_suggestions(suggestions: List[str], max_n: int = MAX_SUGGESTIONS) -> List[str]:
    """Remove near-duplicate suggestions, keeping order."""
    seen_normalised: Set[str] = set()
    unique: List[str] = []
    for s in suggestions:
        # Normalise for dedup: lowercase, strip punctuation
        norm = re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()
        # Also check if one is a substring of another already kept
        is_dup = norm in seen_normalised or any(
            norm in existing or existing in norm
            for existing in seen_normalised
        )
        if not is_dup:
            seen_normalised.add(norm)
            unique.append(s)
        if len(unique) >= max_n:
            break
    return unique


def _humanize_suggestion(text: str) -> str:
    """
    Make suggestions shorter and easier to understand without losing meaning.
    """
    suggestion = " ".join((text or "").strip().split())
    if not suggestion:
        return ""

    exact_rewrites = {
        "What is considered high blood pressure during pregnancy?": "When is blood pressure too high in pregnancy?",
        "What is considered high blood pressure in pregnancy?": "When is blood pressure too high in pregnancy?",
        "Blood pressure monitoring during pregnancy": "How often should I check my blood pressure in pregnancy?",
        "Blood pressure monitoring after delivery": "How often should I check my blood pressure after delivery?",
        "Blood pressure monitoring schedule in pregnancy": "How often should I check my blood pressure in pregnancy?",
        "How is high blood pressure managed in pregnancy?": "How is high blood pressure treated in pregnancy?",
        "How is hypertension treated during pregnancy?": "How is high blood pressure treated in pregnancy?",
        "How is preeclampsia diagnosed?": "How do doctors test for preeclampsia?",
        "How is proteinuria tested in pregnancy?": "How do doctors test for protein in urine in pregnancy?",
        "Risk factors for preeclampsia": "What can raise the risk of preeclampsia?",
        "Risk factors for hypertensive disorders in pregnancy": "What can raise the risk of high blood pressure in pregnancy?",
        "Postpartum preeclampsia warning signs": "What are signs of preeclampsia after delivery?",
        "Headache after delivery — when to worry": "When should I worry about a headache after delivery?",
        "Swelling after delivery and postpartum preeclampsia": "Can swelling after delivery be a sign of preeclampsia?",
        "When to seek help for symptoms after delivery": "When should I get help for symptoms after delivery?",
        "When to call your doctor during pregnancy": "When should I call my doctor in pregnancy?",
        "What are warning signs of preeclampsia?": "What are signs of preeclampsia?",
        "What are early signs of preeclampsia?": "What are early signs of preeclampsia?",
        "Preeclampsia treatment and management": "How is preeclampsia treated?",
        "Can preeclampsia happen after delivery?": "Can preeclampsia happen after delivery?",
        "What causes seizures during pregnancy?": "What can cause seizures in pregnancy?",
        "Eclampsia signs and symptoms": "What are signs of eclampsia?",
        "How to prevent eclampsia seizures": "Can eclampsia seizures be prevented?",
        "Emergency treatment for seizures in pregnancy": "How are seizures treated in pregnancy?",
        "Signs and symptoms of HELLP syndrome": "What are signs of HELLP syndrome?",
        "HELLP syndrome diagnosis criteria": "How do doctors test for HELLP syndrome?",
        "How is HELLP syndrome treated?": "How is HELLP syndrome treated?",
        "HELLP syndrome versus preeclampsia": "What is the difference between HELLP and preeclampsia?",
        "What does protein in urine mean during pregnancy?": "What does protein in urine mean in pregnancy?",
        "Proteinuria and preeclampsia diagnosis": "How is protein in urine linked to preeclampsia?",
        "Proteinuria levels in preeclampsia diagnosis": "How much protein in urine is a warning sign?",
        "Protein creatinine ratio in pregnancy": "What is a protein creatinine ratio in pregnancy?",
        "24-hour urine test for preeclampsia": "What is a 24-hour urine test for preeclampsia?",
        "What medications are safe for blood pressure in pregnancy?": "What blood pressure medicine is safe in pregnancy?",
        "Aspirin for preeclampsia prevention": "Can aspirin help prevent preeclampsia?",
        "Magnesium sulfate use in pregnancy": "Why is magnesium sulfate used in pregnancy?",
    }
    if suggestion in exact_rewrites:
        suggestion = exact_rewrites[suggestion]

    generic_rewrites = [
        ("during pregnancy", "in pregnancy"),
        ("during the postpartum period", "after delivery"),
        ("postpartum period", "after delivery"),
        ("What are warning signs of", "What are signs of"),
        ("Risk factors for", "What raises the risk of"),
        (" versus ", " vs "),
    ]
    for old, new in generic_rewrites:
        suggestion = suggestion.replace(old, new)

    suggestion = re.sub(r"^Severe hypertension warning signs in pregnancy\??$", "What are danger signs of very high blood pressure in pregnancy?", suggestion, flags=re.I)
    suggestion = re.sub(r"^When does high blood pressure become dangerous in pregnancy\??$", "When is high blood pressure dangerous in pregnancy?", suggestion, flags=re.I)
    suggestion = re.sub(r"^Types of hypertension in pregnancy\??$", "What kinds of high blood pressure can happen in pregnancy?", suggestion, flags=re.I)
    suggestion = re.sub(r"^Gestational hypertension vs preeclampsia\??$", "What is the difference between gestational hypertension and preeclampsia?", suggestion, flags=re.I)
    suggestion = re.sub(r"^Headache as a symptom of preeclampsia\??$", "Can a headache be a sign of preeclampsia?", suggestion, flags=re.I)
    suggestion = re.sub(r"^Is headache related to high blood pressure in pregnancy\??$", "Can a headache be caused by high blood pressure in pregnancy?", suggestion, flags=re.I)
    suggestion = re.sub(r"^When should I worry about headaches in pregnancy\??$", "When should I worry about a headache in pregnancy?", suggestion, flags=re.I)
    suggestion = re.sub(r"^Swelling as a sign of preeclampsia\??$", "Can swelling be a sign of preeclampsia?", suggestion, flags=re.I)
    suggestion = re.sub(r"^Normal vs abnormal swelling in pregnancy\??$", "When is swelling not normal in pregnancy?", suggestion, flags=re.I)
    suggestion = re.sub(r"^Sudden swelling in hands and face in pregnancy\??$", "Is sudden swelling in my hands or face a warning sign?", suggestion, flags=re.I)
    suggestion = re.sub(r"^Vision changes as a warning sign of preeclampsia\??$", "Can vision changes be a sign of preeclampsia?", suggestion, flags=re.I)
    suggestion = re.sub(r"^Blurred vision in pregnancy causes\??$", "What can cause blurry vision in pregnancy?", suggestion, flags=re.I)
    suggestion = re.sub(r"^When are vision changes dangerous in pregnancy\??$", "When are vision changes dangerous in pregnancy?", suggestion, flags=re.I)
    suggestion = re.sub(r"^Visual disturbances and high blood pressure in pregnancy\??$", "Can high blood pressure cause vision changes in pregnancy?", suggestion, flags=re.I)
    suggestion = re.sub(r"^What are signs of ([^?]+) after delivery\??$", r"What are signs of \1 after delivery?", suggestion, flags=re.I)
    suggestion = re.sub(r"^What raises the risk of ([^?]+)\??$", r"What can raise the risk of \1?", suggestion, flags=re.I)

    suggestion = suggestion.strip(" -")
    if suggestion:
        suggestion = suggestion[0].upper() + suggestion[1:]
    if suggestion and not suggestion.endswith("?"):
        suggestion += "?"
    return suggestion


# ─────────────────────────── SUGGESTION GENERATORS ───────────────────────────

def _suggestions_from_query_keywords(
    question: str,
    is_postpartum: bool,
) -> List[str]:
    """
    Generate suggestions by matching query keywords to SYMPTOM_QUERY_MAP.
    This is the primary rule-based generator.
    """
    keywords = _extract_query_keywords(question)
    suggestions: List[str] = []

    # Direct keyword matches
    for keyword in keywords:
        if keyword in SYMPTOM_QUERY_MAP:
            suggestions.extend(SYMPTOM_QUERY_MAP[keyword])

    # Compound keyword matches (e.g., "blood pressure" from tokens "blood" + "pressure")
    q_lower = question.lower()
    for compound_key in ["blood pressure"]:
        if compound_key in q_lower and compound_key in SYMPTOM_QUERY_MAP:
            suggestions.extend(SYMPTOM_QUERY_MAP[compound_key])

    # If postpartum, inject postpartum-specific suggestions
    if is_postpartum:
        suggestions = POSTPARTUM_SUGGESTIONS + suggestions

    return suggestions


def _suggestions_from_intent_expansion(
    question: str,
    is_postpartum: bool,
) -> List[str]:
    """
    Generate suggestions by expanding the query along intent axes
    (causes, symptoms, treatment, risk, etc.).
    """
    keywords = _extract_query_keywords(question)

    # Find the most "medical" keyword to use as the topic
    medical_priority = [
        "preeclampsia", "eclampsia", "hellp", "hypertension",
        "headache", "swelling", "edema", "seizure", "proteinuria",
        "vision", "bleeding", "pain", "nausea", "dizziness",
    ]
    topic = None
    for term in medical_priority:
        if term in keywords:
            topic = term
            break

    if not topic:
        # Fall back to the most distinctive keyword
        remaining = keywords - {"pregnancy", "pregnant", "postpartum", "baby"}
        topic = next(iter(remaining), None)

    if not topic:
        return []

    # Add pregnancy/postpartum context
    context_suffix = " after delivery" if is_postpartum else " during pregnancy"

    suggestions = []
    # Pick 3 diverse axes
    axes_to_use = [
        ("symptoms", "symptoms of {topic}"),
        ("warning",  "warning signs of {topic}"),
        ("treatment", "how is {topic} treated"),
    ]
    for _, template in axes_to_use:
        suggestion = template.format(topic=topic) + context_suffix
        # Capitalise first letter, add question mark
        suggestion = suggestion[0].upper() + suggestion[1:]
        if not suggestion.endswith("?"):
            suggestion += "?"
        suggestions.append(suggestion)

    return suggestions


def _suggestions_from_doc_terms(
    question: str,
    docs,
    is_postpartum: bool,
) -> List[str]:
    """
    Generate suggestions using terms extracted from retrieved (but weak) documents.
    These docs weren't strong enough for an answer but contain useful term signals.
    """
    doc_terms = _extract_doc_terms(docs)
    if not doc_terms:
        return []

    query_keywords = _extract_query_keywords(question)
    # Terms in docs but NOT in the original query — these are expansion opportunities
    new_terms = doc_terms - query_keywords

    suggestions = []
    context = "postpartum" if is_postpartum else "pregnancy"

    for term in sorted(new_terms):
        if term in SYMPTOM_QUERY_MAP:
            # Take the first suggestion from the map for this term
            suggestions.append(SYMPTOM_QUERY_MAP[term][0])
        else:
            # Generate a generic query with the term
            suggestion = f"What is {term} in {context}?"
            suggestions.append(suggestion)

        if len(suggestions) >= 3:
            break

    return suggestions


# ─────────────────────────── LLM SUGGESTION GENERATOR (OPTIONAL) ────────────

def _generate_suggestions_llm(
    question: str,
    is_postpartum: bool,
    existing_suggestions: List[str],
) -> Tuple[List[str], int]:
    """
    Use Gemini to generate suggestions when rule-based methods are weak.
    Only called when we have < MIN_RULE_SUGGESTIONS from rules.

    Returns (suggestions, latency_ms).
    Falls back to empty list on any error.
    """
    try:
        context_note = (
            "The patient is in the postpartum period (after delivery)."
            if is_postpartum
            else "The patient is currently pregnant."
        )

        already = "\n".join(f"- {s}" for s in existing_suggestions) if existing_suggestions else "(none)"

        prompt = f"""You are a medical search assistant for a system about hypertensive disorders of pregnancy.

A user asked: "{question}"
The system could not find a good answer.
{context_note}

Already suggested (do NOT repeat these):
{already}

Generate exactly 3 alternative search queries the user could try.
Rules:
- Each query should be a clear, natural-language medical question
- Focus on preeclampsia, eclampsia, HELLP, gestational hypertension, and related symptoms
- Keep each under 15 words
        - Do NOT suggest anything about conditions outside pregnancy/postpartum hypertension
        - Output ONLY the 3 queries, one per line, no numbering, no bullets"""

        t0 = time.time()
        response = generate_text(
            prompt,
            model_name="models/gemini-2.5-flash",
            system_instruction="Output only the requested queries, nothing else.",
            temperature=0.3,
            max_output_tokens=120,
        )
        raw = (response.content or "").strip()
        latency_ms = int((time.time() - t0) * 1000)

        # Parse lines
        suggestions = []
        for line in raw.splitlines():
            line = line.strip().lstrip("•-123456789. ").strip()
            if line and 5 < len(line) < 120:
                # Basic safety check — reject if mentions non-HDP conditions
                blocked = ["diabetes", "cancer", "hiv", "lupus", "thyroid", "depression"]
                if not any(b in line.lower() for b in blocked):
                    suggestions.append(line)

        return suggestions[:3], latency_ms

    except Exception as exc:
        logger.warning("LLM suggestion generation failed: %s", exc)
        return [], 0


# ─────────────────────────── MAIN API ───────────────────────────

def generate_suggestions(
    question: str,
    docs=None,
    user_context=None,
    use_llm: bool = True,
) -> Tuple[List[str], str, int]:
    """
    Generate 3–5 smart suggestions for fallback.

    Args:
        question:     original user question
        docs:         retrieved docs (may be weak/empty)
        user_context: UserContext if available
        use_llm:      whether to try LLM if rule-based is weak

    Returns:
        (suggestions, source_label, latency_ms)
        source_label: "rule_based" | "doc_terms" | "llm" | "general_fallback"
    """
    is_postpartum = _detect_postpartum_context(question, user_context)
    all_suggestions: List[str] = []
    source = "rule_based"
    latency_ms = 0

    # Layer 1: keyword-mapped suggestions
    keyword_suggestions = _suggestions_from_query_keywords(question, is_postpartum)
    all_suggestions.extend(keyword_suggestions)

    # Layer 2: doc-term suggestions (if docs provided)
    if docs:
        doc_suggestions = _suggestions_from_doc_terms(question, docs, is_postpartum)
        all_suggestions.extend(doc_suggestions)
        if doc_suggestions:
            source = "doc_terms"

    # Layer 3: intent expansion
    intent_suggestions = _suggestions_from_intent_expansion(question, is_postpartum)
    all_suggestions.extend(intent_suggestions)

    # Deduplicate
    all_suggestions = _deduplicate_suggestions(all_suggestions)

    # Layer 4: LLM if we still don't have enough
    if use_llm and len(all_suggestions) < MIN_RULE_SUGGESTIONS:
        llm_suggestions, latency_ms = _generate_suggestions_llm(
            question, is_postpartum, all_suggestions,
        )
        if llm_suggestions:
            all_suggestions.extend(llm_suggestions)
            all_suggestions = _deduplicate_suggestions(all_suggestions)
            source = "llm"

    # Layer 5: general fallback if still empty
    if len(all_suggestions) < MIN_RULE_SUGGESTIONS:
        fallback_pool = (
            POSTPARTUM_SUGGESTIONS if is_postpartum else GENERAL_FALLBACK_SUGGESTIONS
        )
        for s in fallback_pool:
            if s not in all_suggestions:
                all_suggestions.append(s)
            if len(all_suggestions) >= MAX_SUGGESTIONS:
                break
        if source == "rule_based":
            source = "general_fallback"

    all_suggestions = [_humanize_suggestion(s) for s in all_suggestions]
    all_suggestions = [s for s in all_suggestions if s]
    all_suggestions = _deduplicate_suggestions(all_suggestions)

    return all_suggestions[:MAX_SUGGESTIONS], source, latency_ms


def build_fallback_response(
    question: str,
    trigger_reason: str,
    retrieved_docs=None,
    user_context=None,
    use_llm: bool = True,
) -> FallbackResult:
    """
    Build a complete smart fallback response.

    Args:
        question:       original user question
        trigger_reason: why fallback fired ("no_docs" | "weak_docs" | "llm_idk")
        retrieved_docs: docs from retrieval (may be empty or weak)
        user_context:   UserContext if available
        use_llm:        whether to use LLM for suggestion generation

    Returns:
        FallbackResult with message, suggestions, and metadata.
    """
    suggestions, source, latency_ms = generate_suggestions(
        question,
        docs=retrieved_docs,
        user_context=user_context,
        use_llm=use_llm,
    )

    is_postpartum = _detect_postpartum_context(question, user_context)

    # Build the message
    message_parts = [f"I could not find a clear answer for **\"{question}\"**."]

    if is_postpartum:
        message_parts.append(
            "\n*This may still matter after delivery too.*"
        )

    message = "\n".join(message_parts)

    return FallbackResult(
        message=message,
        suggestions=suggestions,
        trigger_reason=trigger_reason,
        suggestion_source=source,
        latency_ms=latency_ms,
    )
