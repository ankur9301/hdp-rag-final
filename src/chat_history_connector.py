from __future__ import annotations

import logging
import os
import re
from typing import Any, Optional

from dotenv import load_dotenv
import requests

from src.supabase_store import fetch_session_messages

logger = logging.getLogger(__name__)

load_dotenv()

CHAT_HISTORY_API_URL = (os.getenv("CHAT_HISTORY_API_URL") or "").strip()
CHAT_HISTORY_API_TIMEOUT = float(os.getenv("CHAT_HISTORY_API_TIMEOUT", "10"))
DEMO_STORAGE_MODE = (os.getenv("DEMO_STORAGE_MODE") or "local").strip().lower()


def _first_text(row: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _coerce_history_container(payload: Any) -> list[Any]:
    if isinstance(payload, list):
        return payload

    if not isinstance(payload, dict):
        return []

    for key in ("messages", "history", "chat_history", "data", "items", "results"):
        value = payload.get(key)
        if isinstance(value, list):
            return value
        if isinstance(value, dict):
            nested = _coerce_history_container(value)
            if nested:
                return nested

    # Some APIs return one row as the root object.
    if any(key in payload for key in ("question", "answer", "role", "content", "message")):
        return [payload]

    return []


def _normalize_turns(payload: Any, limit: int) -> list[dict]:
    rows = _coerce_history_container(payload)
    turns: list[dict] = []

    for row in rows:
        if not isinstance(row, dict):
            continue

        role = str(row.get("role") or row.get("sender") or row.get("type") or "").lower()
        content = _first_text(row, ("content", "message", "text", "value"))

        if role in {"user", "human", "question"} and content:
            turns.append({"role": "user", "content": content, "created_at": row.get("created_at")})
            continue

        if role in {"assistant", "ai", "bot", "answer"} and content:
            turns.append({"role": "assistant", "content": content, "created_at": row.get("created_at")})
            continue

        question = _first_text(row, ("question", "user", "human", "prompt", "input"))
        answer = _first_text(row, ("answer", "assistant", "response", "output", "completion"))

        if question:
            turns.append({"role": "user", "content": question, "created_at": row.get("created_at")})
        if answer:
            turns.append({"role": "assistant", "content": answer, "created_at": row.get("created_at")})

    return turns[-limit:]


def fetch_internal_chat_history(
    session_id: Optional[str],
    user_id: Optional[str],
    limit: int = 12,
) -> list[dict]:
    """
    Production chat history reader.

    The external service uses chat_id + user_id query params. In this app, the
    frontend sends that chat_id value in session_id, so session_id is forwarded
    as chat_id.
    """
    if not CHAT_HISTORY_API_URL or not session_id or not user_id:
        return []

    is_local_demo_session = session_id.startswith(("demo_", "sess_"))
    user_id_looks_uuid = bool(re.fullmatch(
        r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
        user_id,
    ))
    if DEMO_STORAGE_MODE == "local" and is_local_demo_session and not user_id_looks_uuid:
        return []

    try:
        resp = requests.get(
            CHAT_HISTORY_API_URL,
            params={"chat_id": session_id, "user_id": user_id},
            headers={"Accept": "application/json"},
            timeout=CHAT_HISTORY_API_TIMEOUT,
        )
        resp.raise_for_status()
        return _normalize_turns(resp.json(), limit=limit)
    except (requests.RequestException, ValueError) as exc:
        logger.warning("Internal chat history fetch failed for chat_id=%s: %s", session_id, exc)
        return []


def fetch_chat_history(
    session_id: Optional[str],
    user_id: Optional[str] = None,
    limit: int = 12,
) -> tuple[list[dict], str]:
    """
    Read history for session hydration.

    Priority:
      1. Internal production chat-history API (CHAT_HISTORY_API_URL)
      2. Supabase demo boilerplate tables
    """
    turns = fetch_internal_chat_history(session_id, user_id, limit=limit)
    if turns:
        return turns, "internal chat-history API"

    turns = fetch_session_messages(session_id or "", user_id=user_id, limit=limit)
    if turns:
        return turns, "demo chat_history fallback"

    return [], "none"
