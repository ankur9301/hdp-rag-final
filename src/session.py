# session.py
# ---------------------------------------------------------
# Session Manager + Conversational Query Resolver
#
# Maintains per-session chat history and resolves anaphoric
# references ("it", "this", "that") using recent conversation
# context before the query hits the rewriter.
#
# Design:
#   - In-memory session store (dict of session_id → history)
#   - TTL-based expiration (default 30 min)
#   - Max history depth (default 10 turns)
#   - Gemini-based reference resolution (only when needed)
#   - Zero added latency for self-contained queries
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

@dataclass
class ChatTurn:
    """A single turn in a conversation."""
    role: str          # "user" or "assistant"
    content: str       # the message text
    timestamp: float   # time.time() when recorded

    def to_display(self, max_chars: int = 300) -> str:
        """Format for inclusion in LLM prompt."""
        text = self.content[:max_chars]
        if len(self.content) > max_chars:
            text += "..."
        return f"{self.role.upper()}: {text}"


@dataclass
class Session:
    """A conversation session with history."""
    session_id: str
    history: List[ChatTurn] = field(default_factory=list)
    running_summary: str = ""
    summary_turn_count: int = 0
    created_at: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)

    def add_turn(self, role: str, content: str) -> None:
        self.history.append(ChatTurn(
            role=role,
            content=content,
            timestamp=time.time(),
        ))
        self.last_active = time.time()

    def get_recent_turns(self, n: int = 6) -> List[ChatTurn]:
        """Get last n turns (default 6 = 3 user + 3 assistant)."""
        return self.history[-n:]

    def get_last_user_query(self) -> Optional[str]:
        """Get the most recent user message (before the current one)."""
        for turn in reversed(self.history):
            if turn.role == "user":
                return turn.content
        return None


@dataclass
class ResolvedQuery:
    """Result of conversational query resolution."""
    original: str           # what the user typed
    resolved: str           # standalone version (may be same as original)
    needed_resolution: bool # True if we had to resolve references
    resolution_reason: str  # why resolution was/wasn't needed
    llm_latency_ms: Optional[int] = None  # ms for resolution LLM call
    used_summary: bool = False


# ─────────────────────────── CONFIG ───────────────────────────

SESSION_TTL_SECONDS = 1800       # 30 minutes
SESSION_MAX_HISTORY = 20         # max turns stored per session
SESSION_MAX_SESSIONS = 500       # max concurrent sessions
RESOLUTION_MAX_TURNS = 6         # how many recent turns to include in resolution prompt
RESOLUTION_MAX_ANSWER_CHARS = 300  # truncate assistant answers in resolution context
SUMMARY_MAX_TURNS = 8            # turns used to refresh rolling summary
SUMMARY_MIN_TURNS = 4            # minimum turns before a summary is useful


# ─────────────────────────── REFERENCE DETECTION ───────────────────────────

# Pronouns and short references that indicate the query depends on context
ANAPHORIC_PATTERNS = [
    r"\bit\b",           # "how do I control it"
    r"\bthat\b",         # "is that dangerous"
    r"\bthis\b",         # "what causes this"
    r"\bthese\b",        # "are these symptoms serious"
    r"\bthose\b",        # "what about those"
    r"\bthe same\b",     # "is the same thing happening"
    r"\bmy (?:condition|symptoms?|issue|problem|situation)\b",
    r"\bthe (?:condition|symptoms?|issue|problem|situation)\b",
    r"\babout (?:it|that|this)\b",
    r"\bfor (?:it|that|this)\b",
    r"\bwith (?:it|that|this)\b",
    r"^should i worry\??$",
    r"^is (?:it|this|that) (?:serious|dangerous)\??$",
    r"^what should i do\??$",
    r"^do i need help\??$",
    r"^what about (?:it|this|that)\??$",
]

# Domain terms that indicate the query is already self-contained
SELF_CONTAINED_TERMS = {
    "preeclampsia", "eclampsia", "hellp", "hypertension",
    "blood pressure", "swelling", "edema", "headache",
    "seizure", "proteinuria", "protein", "vision",
    "nausea", "vomiting", "pain", "cramps",
    "bleeding", "dizziness", "fatigue", "breathing",
    "magnesium", "labetalol", "nifedipine", "aspirin",
    "placenta", "delivery", "labor", "cesarean",
    "pregnancy", "pregnant", "postpartum", "trimester",
    "bp", "systolic", "diastolic",
}

# Very short queries without domain terms almost always need context
MIN_STANDALONE_TOKENS = 3
INCOMPLETE_ENDINGS = {
    "about", "for", "with", "to", "of", "regarding",
    "because", "due", "from",
}
VAGUE_CONCERN_PATTERNS = [
    r"^should i (?:be )?(?:worried|worry)(?: about (?:it|this|that|these|those))?\??$",
    r"^is (?:it|this|that) (?:serious|dangerous|concerning|normal|bad)\??$",
    r"^could (?:it|this|that) be (?:serious|dangerous|concerning|bad)\??$",
    r"^what should i do\??$",
    r"^do i need help\??$",
]


def _normalize_followup_text(query: str) -> str:
    """
    Normalize casual/typo-heavy follow-ups before matching fallback patterns.
    Example: "shoud i worry about this>" -> "should i worry about this".
    """
    q = (query or "").lower().strip()
    q = q.replace("shoud", "should")
    q = re.sub(r"\bworried\b", "worried", q)
    q = re.sub(r"\bworrie(?:d)?\b", "worried", q)
    q = re.sub(r"[^a-z0-9\s?']", " ", q)
    q = re.sub(r"\s+", " ", q).strip()
    q = re.sub(r"\s+\?", "?", q)
    return q


def _needs_resolution(query: str, has_history: bool) -> Tuple[bool, str]:
    """
    Determine if a query needs conversational resolution.

    Returns (needs_resolution, reason).

    Logic:
      1. No history → never needs resolution (nothing to resolve against)
      2. Has anaphoric pronouns ("it", "that", "this") → needs resolution
      3. Very short (≤2 tokens) with no domain terms → needs resolution
      4. Has domain terms → self-contained, skip resolution
      5. Default: skip resolution
    """
    if not has_history:
        return False, "no_history"

    q_lower = query.lower().strip()

    # Check for anaphoric references
    for pattern in ANAPHORIC_PATTERNS:
        if re.search(pattern, q_lower):
            return True, f"anaphoric_reference({pattern.strip()})"

    # Check if query has enough domain terms to stand alone
    has_domain_term = any(term in q_lower for term in SELF_CONTAINED_TERMS)

    # Very short queries without domain terms likely depend on context
    tokens = re.findall(r"[a-zA-Z0-9']+", q_lower)
    if len(tokens) <= MIN_STANDALONE_TOKENS and not has_domain_term:
        return True, f"too_short_no_domain_terms({len(tokens)}_tokens)"

    # Has domain terms → self-contained
    if has_domain_term:
        return False, "has_domain_terms"

    # Medium-length query without domain terms — borderline
    # Check for question words that suggest follow-up
    follow_up_patterns = [
        r"^(?:how|what|why|when|should|can|could|is|are|do|does|will)\b",
        r"^(?:tell me more|more about|explain|elaborate)\b",
        r"\b(?:also|too|as well|in addition)\b",
    ]
    for pattern in follow_up_patterns:
        if re.search(pattern, q_lower):
            return True, f"likely_follow_up({pattern.strip()})"

    return False, "appears_self_contained"


def _is_vague_concern_query(query: str) -> bool:
    q_lower = _normalize_followup_text(query)
    return any(re.search(pattern, q_lower) for pattern in VAGUE_CONCERN_PATTERNS)


def _is_valid_resolved_query(original: str, resolved: str) -> Tuple[bool, str]:
    """
    Reject low-quality standalone rewrites before they hit retrieval.
    """
    candidate = (resolved or "").strip()
    if not candidate:
        return False, "empty"

    tokens = re.findall(r"[a-zA-Z0-9']+", candidate.lower())
    has_domain_term = any(term in candidate.lower() for term in SELF_CONTAINED_TERMS)
    if len(tokens) < 4 and not has_domain_term:
        return False, f"too_short({len(tokens)}_tokens)"

    if tokens and tokens[-1] in INCOMPLETE_ENDINGS:
        return False, f"dangling_ending({tokens[-1]})"

    # "Should I worry about" is syntactically complete enough for the model
    # to emit, but semantically incomplete for retrieval.
    if re.search(r"\b(?:about|for|with|regarding|concerning)\s*$", candidate.lower()):
        return False, "trailing_preposition"

    if _is_vague_concern_query(original):
        if not has_domain_term:
            return False, "vague_concern_without_topic"

    return True, "ok"


def _topic_from_text(text: str) -> str:
    """Convert a prior user question into a compact topic for fallback rewrites."""
    t = _normalize_followup_text(text)
    t = re.sub(r"^(can|could|is|are|do|does|what|why|when|how)\b\s*", "", t)
    t = re.sub(r"\bbe a sign of\b", "related to", t)
    t = re.sub(r"\b(in|during) pregnancy\b", "", t)
    t = re.sub(r"\bshould i worry\b", "", t)
    t = re.sub(r"\s+", " ", t).strip(" ?.")

    symptom_terms = [
        "headache", "vomiting", "nausea", "vision", "blurry vision",
        "blood pressure", "bp", "swelling", "preeclampsia", "eclampsia",
        "hellp", "postpartum", "pregnant", "pregnancy",
    ]
    hits = []
    for term in symptom_terms:
        pattern = r"\b" + re.escape(term) + r"\b"
        if re.search(pattern, t) and term not in hits:
            hits.append(term)

    if hits:
        return " and ".join(hits[:4])

    return t


def _extract_recent_user_topic(session: Session) -> str:
    """
    Find the most recent concrete user medical topic to anchor vague follow-ups.
    """
    for turn in reversed(session.history):
        if turn.role != "user":
            continue

        candidate = (turn.content or "").strip()
        if not candidate:
            continue

        if _needs_resolution(candidate, has_history=True)[0]:
            continue

        if len(re.findall(r"[a-zA-Z0-9']+", candidate.lower())) < 2:
            continue

        return _topic_from_text(candidate) or candidate

    return ""


def _build_resolution_fallback(
    query: str,
    session: Session,
    session_summary: str,
) -> str:
    """
    Deterministic fallback when Gemini returns an unusable standalone query.
    """
    recent_topic = _extract_recent_user_topic(session)
    topic = recent_topic or session_summary.strip()
    topic = re.sub(r"\s+", " ", topic).strip(" .")

    if not topic:
        return query

    q_lower = _normalize_followup_text(query)

    if re.fullmatch(r"should i (?:be )?(?:worried|worry)\??", q_lower):
        return f"warning signs for {topic}"

    if re.fullmatch(r"should i (?:be )?(?:worried|worry) about (?:it|this|that|these|those)\??", q_lower):
        return f"warning signs for {topic}"

    if re.fullmatch(r"is (?:it|this|that) (?:serious|dangerous|concerning|bad)\??", q_lower):
        return f"is {topic} concerning or dangerous in pregnancy"

    if re.fullmatch(r"could (?:it|this|that) be (?:serious|dangerous|concerning|bad)\??", q_lower):
        return f"could {topic} be concerning or dangerous in pregnancy"

    if re.fullmatch(r"is (?:it|this|that) normal\??", q_lower):
        return f"is {topic} normal or a warning sign in pregnancy"

    if re.fullmatch(r"what should i do\??", q_lower):
        return f"what to do for {topic}"

    if re.fullmatch(r"do i need help\??", q_lower):
        return f"when to get help for {topic}"

    return query


# ─────────────────────────── LLM RESOLUTION ───────────────────────────

RESOLUTION_SYSTEM_PROMPT = """You are a medical conversation assistant. Your ONLY job is to \
rewrite a follow-up question into a standalone question that can be understood without \
any conversation history.

Rules:
1. Output ONLY the rewritten standalone question. No explanation, no preamble.
2. Use the session summary and recent conversation to identify the current medical topic.
3. Replace pronouns ("it", "that", "this") and vague concern questions with the specific medical topic from the conversation.
4. Preserve the user's original intent exactly.
5. If the question expresses concern ("should I worry?", "is this serious?"), keep that concern framing while making the topic explicit.
6. Keep the rewritten question concise — under 30 words.
7. If the question is already standalone, output it unchanged.
8. Do NOT add medical information that wasn't in the original question or clearly established in the conversation summary.
9. Do NOT answer the question — just rewrite it."""

SUMMARY_SYSTEM_PROMPT = """You maintain a compact rolling summary of a medical chat session.

Write a concise summary for future query resolution.

Rules:
1. Keep it under 80 words.
2. Focus only on the active medical topic, important symptoms, pregnancy/postpartum timing, blood pressure values, and unresolved concerns.
3. Do not answer the medical question.
4. Do not add facts not present in the conversation.
5. Prefer the user's own medical topic over general assistant explanation.
6. Output only the summary text."""

SUMMARY_USER_TEMPLATE = """Existing summary:
{existing_summary}

Recent conversation:
{history}

Updated compact session summary:"""

RESOLUTION_USER_TEMPLATE = """Session summary:
{summary}

Recent conversation:
{history}

Current question (may reference previous messages):
{question}

Standalone version of the question:"""

# Override the older line-only resolver prompt with a structured decision prompt.
# Keeping the original text above makes the change easy to diff/revert during demos.
RESOLUTION_SYSTEM_PROMPT = """You are the session query resolver for a medical RAG chat.

Your job is NOT to answer medical questions. Your job is to decide whether the user's
current message depends on the previous chat, and if it does, rewrite it into a
standalone retrieval question.

Return ONLY valid JSON with this exact shape:
{
  "depends_on_history": true,
  "referenced_topic": "headache and vomiting during pregnancy",
  "standalone_query": "Should I worry about headache and vomiting during pregnancy?",
  "reason": "The phrase 'should I worry' refers to the symptoms discussed earlier.",
  "confidence": 0.91
}

Rules:
1. If the current question is already clear by itself, set depends_on_history=false and standalone_query to the original question.
2. If the user says vague concern phrases like "should I worry", "is it dangerous", "is this normal", "what should I do", "could that be bad", infer the topic from recent conversation.
3. Replace pronouns and vague references ("it", "this", "that", "these symptoms", "my issue") with the concrete medical topic from the chat.
4. Preserve the user's intent exactly. Do not answer the question.
5. Do not add medical facts that are not in the chat. You may only carry forward the user's symptoms, pregnancy/postpartum timing, blood pressure values, and previously discussed condition names.
6. Prefer the most recent concrete user medical topic over older topics.
7. If the user changes topic with a standalone question, do not force old context into it.
8. Keep standalone_query under 35 words."""

RESOLUTION_USER_TEMPLATE = """Session summary:
{summary}

Recent conversation:
{history}

Current question:
{question}

JSON decision:"""


def _format_turns(turns: List[ChatTurn], max_chars: int) -> str:
    lines = []
    for turn in turns:
        lines.append(turn.to_display(max_chars=max_chars))
    return "\n".join(lines)


def _summarize_with_llm(
    existing_summary: str,
    recent_turns: List[ChatTurn],
    gemini_model_name: str = "models/gemini-2.5-flash",
) -> Tuple[str, int]:
    """
    Refresh a compact rolling session summary using recent turns plus the
    existing summary as memory compression.
    """
    history_text = _format_turns(recent_turns, max_chars=RESOLUTION_MAX_ANSWER_CHARS)
    user_prompt = SUMMARY_USER_TEMPLATE.format(
        existing_summary=existing_summary or "(none yet)",
        history=history_text,
    )

    t0 = time.time()
    try:
        response = generate_text(
            user_prompt,
            model_name=gemini_model_name,
            system_instruction=SUMMARY_SYSTEM_PROMPT,
            temperature=0.0,
            max_output_tokens=120,
        )
        summary = (response.content or "").strip()
        if not summary:
            summary = existing_summary or ""
        if len(summary) > 600:
            summary = summary[:600].strip()

        latency_ms = int((time.time() - t0) * 1000)
        return summary, latency_ms

    except Exception as exc:
        logger.warning("Session summary LLM failed (%s) — keeping prior summary.", exc)
        latency_ms = int((time.time() - t0) * 1000)
        return existing_summary or "", latency_ms


def _resolve_with_llm(
    query: str,
    recent_turns: List[ChatTurn],
    session_summary: str = "",
    gemini_model_name: str = "models/gemini-2.5-flash",
) -> Tuple[str, int]:
    """
    Use Gemini to resolve conversational references.

    Returns (resolved_query, latency_ms).
    Falls back to original query on any error.
    """
    # Format history for prompt
    history_text = _format_turns(recent_turns, max_chars=RESOLUTION_MAX_ANSWER_CHARS)

    user_prompt = RESOLUTION_USER_TEMPLATE.format(
        summary=session_summary or "(none)",
        history=history_text,
        question=query,
    )

    t0 = time.time()
    try:
        response = generate_text(
            user_prompt,
            model_name=gemini_model_name,
            system_instruction=RESOLUTION_SYSTEM_PROMPT,
            temperature=0.0,
            max_output_tokens=150,
        )
        raw = (response.content or "").strip()

        # Take first line only
        resolved = raw.splitlines()[0].strip() if raw else query

        # Basic validation
        if not resolved or len(resolved) < 3:
            resolved = query
        if len(resolved) > 200:
            resolved = query  # LLM went off the rails

        latency_ms = int((time.time() - t0) * 1000)
        return resolved, latency_ms

    except Exception as exc:
        logger.warning("Resolution LLM failed (%s) — using original query.", exc)
        latency_ms = int((time.time() - t0) * 1000)
        return query, latency_ms


# ─────────────────────────── SESSION STORE ───────────────────────────

def _parse_json_object(raw: str) -> dict:
    """Parse a JSON object, tolerating fenced Markdown around it."""
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        text = match.group(0)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Gemini occasionally emits almost-JSON with an unterminated string.
        # Pull the critical fields out so the resolver can still use history.
        standalone = ""
        standalone_match = re.search(
            r'"standalone_query"\s*:\s*"([^"]+)',
            text,
            flags=re.DOTALL,
        )
        if standalone_match:
            standalone = standalone_match.group(1)
            standalone = re.sub(r"\s+", " ", standalone).strip()

        depends_match = re.search(
            r'"depends_on_history"\s*:\s*(true|false)',
            text,
            flags=re.IGNORECASE,
        )
        depends = depends_match and depends_match.group(1).lower() == "true"

        confidence = 0.0
        confidence_match = re.search(r'"confidence"\s*:\s*([0-9.]+)', text)
        if confidence_match:
            confidence = float(confidence_match.group(1))

        return {
            "depends_on_history": bool(depends),
            "standalone_query": standalone,
            "reason": "best_effort_json_repair",
            "confidence": confidence,
        }


def _resolve_with_llm(
    query: str,
    recent_turns: List[ChatTurn],
    session_summary: str = "",
    gemini_model_name: str = "models/gemini-2.5-flash",
) -> Tuple[bool, str, str, float, int]:
    """
    Use Gemini to decide whether a query depends on session history.

    Returns:
        (depends_on_history, standalone_query, reason, confidence, latency_ms)
    """
    history_text = _format_turns(recent_turns, max_chars=RESOLUTION_MAX_ANSWER_CHARS)
    user_prompt = RESOLUTION_USER_TEMPLATE.format(
        summary=session_summary or "(none)",
        history=history_text,
        question=query,
    )

    t0 = time.time()
    try:
        response = generate_text(
            user_prompt,
            model_name=gemini_model_name,
            system_instruction=RESOLUTION_SYSTEM_PROMPT,
            temperature=0.0,
            max_output_tokens=220,
        )
        data = _parse_json_object(response.content or "")

        depends = bool(data.get("depends_on_history"))
        resolved = str(data.get("standalone_query") or query).strip()
        reason = str(data.get("reason") or "llm_json").strip()
        confidence_raw = data.get("confidence", 0.0)
        try:
            confidence = float(confidence_raw)
        except (TypeError, ValueError):
            confidence = 0.0

        if not resolved or len(resolved) < 3 or len(resolved) > 240:
            resolved = query
            depends = False
            reason = f"{reason}|invalid_standalone_query"

        latency_ms = int((time.time() - t0) * 1000)
        return depends, resolved, reason, confidence, latency_ms

    except Exception as exc:
        logger.warning("Resolution LLM failed (%s) — falling back to rules.", exc)
        latency_ms = int((time.time() - t0) * 1000)
        return False, query, f"llm_error:{exc}", 0.0, latency_ms


class SessionStore:
    """
    In-memory session store with TTL expiration.

    For production, replace with Redis or a database.
    For a single-instance deployment (Cloud Run concurrency=1), this is fine.
    """

    def __init__(
        self,
        ttl: int = SESSION_TTL_SECONDS,
        max_history: int = SESSION_MAX_HISTORY,
        max_sessions: int = SESSION_MAX_SESSIONS,
    ):
        self._sessions: Dict[str, Session] = {}
        self._ttl = ttl
        self._max_history = max_history
        self._max_sessions = max_sessions

    def get_or_create(self, session_id: str) -> Session:
        """Get existing session or create a new one."""
        self._cleanup_expired()

        if session_id in self._sessions:
            session = self._sessions[session_id]
            session.last_active = time.time()
            return session

        # Evict oldest if at capacity
        if len(self._sessions) >= self._max_sessions:
            oldest_id = min(
                self._sessions,
                key=lambda k: self._sessions[k].last_active,
            )
            del self._sessions[oldest_id]

        session = Session(session_id=session_id)
        self._sessions[session_id] = session
        return session

    def add_turn(self, session_id: str, role: str, content: str) -> None:
        """Add a turn to a session's history."""
        session = self.get_or_create(session_id)
        session.add_turn(role, content)

        # Trim history if too long
        if len(session.history) > self._max_history:
            session.history = session.history[-self._max_history:]

    def hydrate_if_empty(self, session_id: str, turns: List[dict]) -> int:
        """Seed an empty in-memory session from persisted chat turns."""
        if not session_id or not turns:
            return 0

        session = self.get_or_create(session_id)
        if session.history:
            return 0

        count = 0
        for turn in turns[-self._max_history:]:
            role = turn.get("role")
            content = turn.get("content")
            if role in {"user", "assistant"} and content:
                session.add_turn(role, content)
                count += 1

        return count

    def _refresh_summary_if_needed(self, session: Session) -> str:
        """
        Maintain a compact rolling summary lazily.
        We only refresh when enough new turns exist to matter.
        """
        if len(session.history) < SUMMARY_MIN_TURNS:
            return session.running_summary

        if session.summary_turn_count == len(session.history):
            return session.running_summary

        recent_for_summary = session.get_recent_turns(n=SUMMARY_MAX_TURNS)
        updated_summary, _ = _summarize_with_llm(
            session.running_summary,
            recent_for_summary,
        )

        if updated_summary:
            session.running_summary = updated_summary
        session.summary_turn_count = len(session.history)
        return session.running_summary

    def get_session(self, session_id: str) -> Optional[Session]:
        """Get a session if it exists and isn't expired."""
        if session_id not in self._sessions:
            return None
        session = self._sessions[session_id]
        if time.time() - session.last_active > self._ttl:
            del self._sessions[session_id]
            return None
        return session

    def resolve_query(
        self,
        session_id: str,
        query: str,
    ) -> ResolvedQuery:
        """
        Main entry point: resolve a query using session history if needed.

        This is the function chat_core.py calls before the rewriter.
        """
        session = self.get_session(session_id)
        has_history = session is not None and len(session.history) > 0

        if not has_history:
            return ResolvedQuery(
                original=query,
                resolved=query,
                needed_resolution=False,
                resolution_reason="no_history",
            )

        # Get recent turns for context
        recent = session.get_recent_turns(n=RESOLUTION_MAX_TURNS)
        summary = self._refresh_summary_if_needed(session)

        depends, resolved, llm_reason, confidence, latency_ms = _resolve_with_llm(
            query,
            recent,
            session_summary=summary,
        )

        if not depends:
            rule_needs_res, rule_reason = _needs_resolution(query, has_history=True)
            if not rule_needs_res:
                return ResolvedQuery(
                    original=query,
                    resolved=query,
                    needed_resolution=False,
                    resolution_reason=f"llm_independent(conf={confidence:.2f}):{llm_reason}|rule:{rule_reason}",
                    llm_latency_ms=latency_ms,
                    used_summary=bool(summary),
                )

            fallback_resolved = _build_resolution_fallback(query, session, summary)
            fallback_valid, fallback_reason = _is_valid_resolved_query(query, fallback_resolved)
            if fallback_valid:
                return ResolvedQuery(
                    original=query,
                    resolved=fallback_resolved,
                    needed_resolution=True,
                    resolution_reason=(
                        f"llm_independent_but_rules_need_context(conf={confidence:.2f}):"
                        f"{llm_reason}|rule:{rule_reason}|fallback:{fallback_reason}"
                    ),
                    llm_latency_ms=latency_ms,
                    used_summary=bool(summary),
                )

            return ResolvedQuery(
                original=query,
                resolved=query,
                needed_resolution=True,
                resolution_reason=(
                    f"llm_independent_but_rules_need_context(conf={confidence:.2f}):"
                    f"{llm_reason}|rule:{rule_reason}|fallback_failed:{fallback_reason}"
                ),
                llm_latency_ms=latency_ms,
                used_summary=bool(summary),
            )

        is_valid, validation_reason = _is_valid_resolved_query(query, resolved)
        if is_valid:
            reason = f"llm_depends(conf={confidence:.2f}):{llm_reason}|valid:{validation_reason}"
        else:
            fallback_resolved = _build_resolution_fallback(query, session, summary)
            fallback_valid, fallback_reason = _is_valid_resolved_query(query, fallback_resolved)
            if fallback_valid:
                resolved = fallback_resolved
                reason = (
                    f"llm_depends(conf={confidence:.2f}):{llm_reason}|"
                    f"llm_invalid:{validation_reason}|fallback:{fallback_reason}"
                )
            else:
                resolved = query
                reason = (
                    f"llm_depends(conf={confidence:.2f}):{llm_reason}|"
                    f"llm_invalid:{validation_reason}|fallback_failed:{fallback_reason}"
                )

        return ResolvedQuery(
            original=query,
            resolved=resolved,
            needed_resolution=True,
            resolution_reason=reason,
            llm_latency_ms=latency_ms,
            used_summary=bool(summary),
        )

    def _cleanup_expired(self) -> None:
        """Remove expired sessions."""
        now = time.time()
        expired = [
            sid for sid, s in self._sessions.items()
            if now - s.last_active > self._ttl
        ]
        for sid in expired:
            del self._sessions[sid]

    @property
    def active_count(self) -> int:
        return len(self._sessions)
