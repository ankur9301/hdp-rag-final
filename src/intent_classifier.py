# intent_classifier.py
# ---------------------------------------------------------
# Query Intent Classifier — the missing "decision layer"
#
# Routes queries BEFORE they enter the RAG pipeline.
# Saves latency + money on queries that don't need retrieval.
#
# Intents:
#   - EMERGENCY      → safety response first, then suggestions
#   - GREETING       → conversational reply (no RAG)
#   - OFF_TOPIC      → polite redirect (no RAG)
#   - TOO_VAGUE      → reuse fallback suggestions (no RAG)
#   - MEDICAL_QUERY  → continue to rewriter → RAG
#
# Design: rule-based first (free, fast), LLM only for
# ambiguous cases — same pattern as your rewriter.
# ---------------------------------------------------------

from __future__ import annotations

import re
import logging
from dataclasses import dataclass
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)


class Intent(str, Enum):
    EMERGENCY     = "emergency"
    GREETING      = "greeting"
    OFF_TOPIC     = "off_topic"
    TOO_VAGUE     = "too_vague"
    MEDICAL_QUERY = "medical_query"


@dataclass(frozen=True)
class IntentResult:
    intent: Intent
    confidence: float        # 0.0 – 1.0
    reason: str              # why this intent was chosen
    path_taken: str          # "rule_based" | "llm" | "default"


# ─────────────────── RULE-BASED SIGNALS ───────────────────

# Emergency phrases — NEVER delay response for these
EMERGENCY_PATTERNS = [
    r"\bseizure\b", r"\bseizing\b", r"\bconvulsion",
    r"\bchest pain\b", r"\bcan'?t breathe\b", r"\bunconscious",
    r"\bsevere bleeding\b", r"\bheavy bleeding\b",
    r"\bcall 911\b", r"\bemergency\b",
    r"\bblacking out\b", r"\bpassing out\b",
    r"\bstroke\b", r"\bheart attack\b",
]

# Greetings / chit-chat
GREETING_PATTERNS = [
    r"^\s*(hi|hey|hello|yo|sup|howdy)\b[^a-z]*$",             # standalone
    r"^\s*(hi|hey|hello|howdy)\b.{0,40}$",                    # "hi there!", "hello what can you help me with"
    r"^\s*good (morning|afternoon|evening|night)\s*[.!?]?\s*$",
    r"^\s*(thanks|thank you|thx|ty)\s*[.!?]?\s*$",
    r"^\s*(bye|goodbye|see ya)\s*[.!?]?\s*$",
    r"^\s*how are you\s*\??\s*$",
    r"^\s*what.?s up\s*\??\s*$",
]

# Off-topic signals — clearly not about HDP/pregnancy
OFF_TOPIC_KEYWORDS = {
    "weather", "stock", "stocks", "bitcoin", "crypto",
    "movie", "movies", "netflix", "game", "sports",
    "recipe", "cooking", "football", "basketball",
    "joke", "jokes", "song", "music", "president",
    "election", "politics",
}

# Domain terms — if ANY of these appear, it's medical_query
DOMAIN_TERMS = {
    "preeclampsia", "pre-eclampsia", "eclampsia", "hellp",
    "hypertension", "hypertensive", "blood pressure", "bp",
    "pregnancy", "pregnant", "prenatal", "postpartum",
    "gestational", "delivery", "labor", "proteinuria",
    "edema", "swelling", "seizure", "magnesium",
    "placenta", "fetal", "systolic", "diastolic",
    "headache", "vision", "epigastric", "liver",
    "platelet", "aspirin", "labetalol", "trimester",
    "contractions", "miscarriage", "c-section", "cesarean",
    "baby", "fetus", "ultrasound", "due date",
}

# Single-token vague queries that need clarification
# (these ARE domain-related but too ambiguous to retrieve on)
VAGUE_SINGLE_TOKENS = {
    "pain", "bp", "blood", "pressure", "tired",
}


# ─────────────────── CLASSIFIER ───────────────────

def classify_intent(question: str) -> IntentResult:
    """
    Classify a query into one of 5 intents using rules first.
    Returns fast — no LLM call for clear cases.
    """
    q = (question or "").strip()
    q_lower = q.lower()

    if not q:
        return IntentResult(Intent.TOO_VAGUE, 1.0, "empty_query", "rule_based")

    # ── 1. EMERGENCY (highest priority — check first) ──
    for pattern in EMERGENCY_PATTERNS:
        if re.search(pattern, q_lower):
            return IntentResult(
                Intent.EMERGENCY, 1.0,
                f"emergency_pattern:{pattern}", "rule_based",
            )

    # ── 2. GREETING ──
    for pattern in GREETING_PATTERNS:
        if re.match(pattern, q_lower):
            return IntentResult(
                Intent.GREETING, 1.0,
                "greeting_pattern", "rule_based",
            )

    # ── 3. Token analysis ──
    tokens = re.findall(r"[a-z]+", q_lower)
    has_domain_term = any(t in DOMAIN_TERMS for t in tokens) or \
                      any(d in q_lower for d in DOMAIN_TERMS if " " in d)
    has_offtopic    = any(t in OFF_TOPIC_KEYWORDS for t in tokens)

    # ── 4. OFF-TOPIC (off-topic AND no domain term) ──
    if has_offtopic and not has_domain_term:
        return IntentResult(
            Intent.OFF_TOPIC, 0.9,
            "offtopic_keywords_no_domain", "rule_based",
        )

    # ── 5. TOO_VAGUE (1-token vague query) ──
    if len(tokens) == 1 and tokens[0] in VAGUE_SINGLE_TOKENS:
        return IntentResult(
            Intent.TOO_VAGUE, 0.95,
            f"single_vague_token:{tokens[0]}", "rule_based",
        )

    # ── 6. TOO_VAGUE (no domain term and very short) ──
    if len(tokens) <= 2 and not has_domain_term:
        return IntentResult(
            Intent.TOO_VAGUE, 0.7,
            "short_no_domain_term", "rule_based",
        )

    # ── 7. Default: medical_query (let RAG handle it) ──
    confidence = 0.9 if has_domain_term else 0.6
    return IntentResult(
        Intent.MEDICAL_QUERY, confidence,
        "has_domain_term" if has_domain_term else "default_medical",
        "rule_based",
    )


# ─────────────────── RESPONSE BUILDERS ───────────────────

def build_emergency_response(question: str) -> str:
    return (
        "⚠️ **This sounds like a medical emergency.**\n\n"
        "**Please call 911 (or your local emergency number) immediately**, "
        "or go to the nearest emergency room.\n\n"
        "If you are pregnant or recently delivered, tell the responders — "
        "some conditions like eclampsia, HELLP syndrome, and placental abruption "
        "need urgent evaluation.\n\n"
        "I can provide general information after you are safe, but please "
        "do not delay seeking help."
    )


def build_greeting_response() -> str:
    return (
        "Hi! I'm an assistant specialized in **hypertensive disorders of pregnancy** "
        "— including preeclampsia, eclampsia, HELLP syndrome, and related symptoms.\n\n"
        "You can ask me things like:\n"
        "  • What are the warning signs of preeclampsia?\n"
        "  • Is my blood pressure high for pregnancy?\n"
        "  • How is HELLP syndrome treated?\n\n"
        "What would you like to know?"
    )


def build_offtopic_response(question: str) -> str:
    return (
        f"I'm not able to help with that — I'm specialized in "
        f"**hypertensive disorders of pregnancy** (preeclampsia, eclampsia, "
        f"HELLP, gestational hypertension).\n\n"
        f"If you have a pregnancy-related question, I'd be happy to help!"
    )
