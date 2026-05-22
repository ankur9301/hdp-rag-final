from __future__ import annotations

import logging
import os
import re
from datetime import datetime, timezone
from typing import Optional

import requests

from src.rewriter import UserContext

logger = logging.getLogger(__name__)


RAW_SUPABASE_URL = (os.getenv("SUPABASE_URL") or "").rstrip("/")
SUPABASE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or os.getenv("SUPABASE_ANON_KEY") or ""
DEMO_STORAGE_MODE = (os.getenv("DEMO_STORAGE_MODE") or "local").strip().lower()

# Supports both:
#   https://project.supabase.co
#   https://project.supabase.co/rest/v1
SUPABASE_REST_URL = (
    RAW_SUPABASE_URL
    if RAW_SUPABASE_URL.endswith("/rest/v1")
    else f"{RAW_SUPABASE_URL}/rest/v1"
)

PENDING_USER_MESSAGES: dict[tuple[str, str], str] = {}

LOCAL_USERS: dict[str, dict] = {
    "demo_1": {
        "user_id": "demo_1",
        "label": "Demo 1 - 24 weeks",
        "profile": {
            "full_name": "Demo 1 - 24 weeks",
            "age": 28,
            "gestational_week": 24,
            "trimester": "second",
            "days_until_due": 112,
            "bp_systolic": 118,
            "bp_diastolic": 76,
        },
    },
    "demo_2": {
        "user_id": "demo_2",
        "label": "Demo 2 - postpartum",
        "profile": {
            "full_name": "Demo 2 - postpartum",
            "age": 29,
            "gestational_week": None,
            "trimester": "postpartum",
            "days_until_due": -10,
            "bp_systolic": 135,
            "bp_diastolic": 85,
        },
    },
}

LOCAL_SESSIONS: dict[str, dict] = {
    "demo_1_chat_1": {
        "session_id": "demo_1_chat_1",
        "user_id": "demo_1",
        "title": "Headache and vomiting",
        "created_at": "2026-05-01T10:00:00Z",
    },
    "demo_2_chat_1": {
        "session_id": "demo_2_chat_1",
        "user_id": "demo_2",
        "title": "Postpartum symptoms",
        "created_at": "2026-05-01T10:05:00Z",
    },
}

LOCAL_HISTORY: dict[str, list[dict]] = {
    "demo_1_chat_1": [
        {
            "role": "user",
            "content": "headache and vomiting",
            "created_at": "2026-05-01T10:00:00Z",
        },
        {
            "role": "assistant",
            "content": "Headache and vomiting in pregnancy can be warning symptoms, especially after 20 weeks. Ask about persistence, vision changes, upper belly pain, swelling, and blood pressure.",
            "created_at": "2026-05-01T10:00:10Z",
        },
    ],
    "demo_2_chat_1": [
        {
            "role": "user",
            "content": "blurred vision after delivery",
            "created_at": "2026-05-01T10:05:00Z",
        },
        {
            "role": "assistant",
            "content": "Blurred vision after delivery can be concerning and should be discussed urgently with a clinician, especially with headache or high blood pressure.",
            "created_at": "2026-05-01T10:05:10Z",
        },
    ],
}


def _enabled() -> bool:
    return bool(RAW_SUPABASE_URL and SUPABASE_KEY)


def _demo_uses_supabase() -> bool:
    return DEMO_STORAGE_MODE in {"supabase", "db", "database"}


def _url(table: str) -> str:
    return f"{SUPABASE_REST_URL}/{table}"


def _headers(prefer: Optional[str] = None) -> dict[str, str]:
    headers = {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": "application/json",
    }
    if prefer:
        headers["Prefer"] = prefer
    return headers


def _profile_id_from_user_id(user_id: str) -> Optional[int]:
    if user_id and user_id.startswith("user_"):
        suffix = user_id.removeprefix("user_")
        if suffix.isdigit():
            return int(suffix)
    if user_id and user_id.isdigit():
        return int(user_id)
    return None


def _profile_row_to_user(row: dict) -> dict:
    profile_id = row.get("id")
    return {
        "user_id": f"user_{profile_id}",
        "label": row.get("full_name") or f"user_{profile_id}",
        "profile": row,
    }


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_user_id(full_name: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", full_name.strip().lower()).strip("_")
    return base or "demo_user"


def _local_user_context(user_id: str) -> Optional[UserContext]:
    user = LOCAL_USERS.get(user_id)
    if not user:
        return None

    row = user.get("profile", {})
    return UserContext(
        age=row.get("age"),
        gestational_week=row.get("gestational_week"),
        trimester=row.get("trimester"),
        days_until_due=row.get("days_until_due"),
        bp_systolic=row.get("bp_systolic"),
        bp_diastolic=row.get("bp_diastolic"),
        has_hypertension=(
            (row.get("bp_systolic") or 0) >= 140
            or (row.get("bp_diastolic") or 0) >= 90
        ),
    )


def _local_sessions(user_id: str) -> list[dict]:
    return [
        dict(session)
        for session in sorted(
            LOCAL_SESSIONS.values(),
            key=lambda item: item.get("created_at", ""),
            reverse=True,
        )
        if session.get("user_id") == user_id
    ]


def list_users() -> list[dict]:
    users = [dict(user) for user in LOCAL_USERS.values()]
    if not _enabled() or not _demo_uses_supabase():
        return users

    params = {
        "select": "id,full_name,age,gestational_week,trimester,days_until_due,bp_systolic,bp_diastolic",
        "order": "id.asc",
    }
    try:
        resp = requests.get(_url("users_profile"), params=params, headers=_headers(), timeout=10)
        resp.raise_for_status()
        supabase_users = [_profile_row_to_user(row) for row in resp.json()]
    except requests.RequestException as exc:
        logger.warning("Supabase list users failed: %s", exc)
        return users

    seen = {user["user_id"] for user in users}
    users.extend(user for user in supabase_users if user["user_id"] not in seen)
    return users


def create_user_profile(full_name: str) -> Optional[dict]:
    if not full_name.strip():
        return None

    local_id = _safe_user_id(full_name)
    suffix = 2
    while local_id in LOCAL_USERS:
        local_id = f"{_safe_user_id(full_name)}_{suffix}"
        suffix += 1

    fallback_user = {
        "user_id": local_id,
        "label": full_name.strip(),
        "profile": {
            "full_name": full_name.strip(),
            "age": None,
            "gestational_week": None,
            "trimester": None,
            "days_until_due": None,
            "bp_systolic": None,
            "bp_diastolic": None,
        },
    }

    if not _enabled() or not _demo_uses_supabase():
        LOCAL_USERS[local_id] = fallback_user
        return fallback_user

    payload = {
        "full_name": full_name.strip(),
        "age": None,
        "gestational_week": None,
        "trimester": None,
        "days_until_due": None,
        "bp_systolic": None,
        "bp_diastolic": None,
    }
    try:
        resp = requests.post(
            _url("users_profile"),
            json=payload,
            headers=_headers("return=representation"),
            timeout=10,
        )
        resp.raise_for_status()
        rows = resp.json()
        return _profile_row_to_user(rows[0]) if rows else None
    except requests.RequestException as exc:
        logger.warning("Supabase create user failed: %s", exc)
        LOCAL_USERS[local_id] = fallback_user
        return fallback_user


def fetch_user_context(user_id: str) -> Optional[UserContext]:
    local_ctx = _local_user_context(user_id)
    if local_ctx:
        return local_ctx

    if not _enabled() or not user_id:
        return None

    profile_id = _profile_id_from_user_id(user_id)
    params = {
        "select": "id,full_name,age,gestational_week,trimester,days_until_due,bp_systolic,bp_diastolic",
        "limit": "1",
    }
    if profile_id is not None:
        params["id"] = f"eq.{profile_id}"
    else:
        params["full_name"] = f"eq.{user_id}"

    try:
        resp = requests.get(_url("users_profile"), params=params, headers=_headers(), timeout=10)
        resp.raise_for_status()
        rows = resp.json()
    except requests.RequestException as exc:
        logger.warning("Supabase user context fetch failed for %s: %s", user_id, exc)
        return None

    if not rows:
        return None

    row = rows[0]
    return UserContext(
        age=row.get("age"),
        gestational_week=row.get("gestational_week"),
        trimester=row.get("trimester"),
        days_until_due=row.get("days_until_due"),
        bp_systolic=row.get("bp_systolic"),
        bp_diastolic=row.get("bp_diastolic"),
        has_hypertension=(
            (row.get("bp_systolic") or 0) >= 140
            or (row.get("bp_diastolic") or 0) >= 90
        ),
    )


def list_sessions(user_id: str) -> list[dict]:
    sessions = _local_sessions(user_id)
    if not _enabled() or not _demo_uses_supabase() or not user_id:
        return sessions

    params = {
        "user_id": f"eq.{user_id}",
        "select": "session_id,user_id,created_at",
        "order": "created_at.desc",
    }
    try:
        resp = requests.get(_url("chat_sessions"), params=params, headers=_headers(), timeout=10)
        resp.raise_for_status()
        supabase_sessions = resp.json()
    except requests.RequestException as exc:
        logger.warning("Supabase list sessions failed for %s: %s", user_id, exc)
        return sessions

    for session in supabase_sessions:
        session["title"] = session.get("session_id") or "New Chat"
    seen = {session["session_id"] for session in sessions}
    sessions.extend(session for session in supabase_sessions if session["session_id"] not in seen)
    return sessions


def ensure_session(session_id: str, user_id: str, title: str = "New Chat") -> None:
    if session_id and user_id and session_id not in LOCAL_SESSIONS:
        LOCAL_SESSIONS[session_id] = {
            "session_id": session_id,
            "user_id": user_id,
            "title": title,
            "created_at": _now_iso(),
        }
        LOCAL_HISTORY.setdefault(session_id, [])

    if not _enabled() or not _demo_uses_supabase() or not session_id or not user_id:
        return

    payload = {
        "session_id": session_id,
        "user_id": user_id,
    }
    try:
        resp = requests.post(
            _url("chat_sessions"),
            json=payload,
            headers=_headers("resolution=merge-duplicates"),
            timeout=10,
        )
        resp.raise_for_status()
    except requests.RequestException as exc:
        logger.warning("Supabase session upsert failed for %s: %s", session_id, exc)


def create_session(user_id: str, session_id: str) -> dict:
    ensure_session(session_id, user_id)
    return {
        "session_id": session_id,
        "user_id": user_id,
        "title": "New Chat",
    }


def fetch_session_messages(session_id: str, user_id: Optional[str] = None, limit: int = 12) -> list[dict]:
    local_turns = LOCAL_HISTORY.get(session_id, [])[-limit:]
    if not _enabled() or not _demo_uses_supabase() or not session_id:
        return [dict(turn) for turn in local_turns]

    params = {
        "session_id": f"eq.{session_id}",
        "select": "id,session_id,question,answer,created_at",
        "order": "created_at.asc",
        "limit": str(limit),
    }
    try:
        resp = requests.get(_url("chat_history"), params=params, headers=_headers(), timeout=10)
        resp.raise_for_status()
        rows = resp.json()
    except requests.RequestException as exc:
        logger.warning("Supabase session fetch failed for %s: %s", session_id, exc)
        return [dict(turn) for turn in local_turns]

    turns: list[dict] = []
    for row in rows:
        if row.get("question"):
            turns.append({
                "role": "user",
                "content": row["question"],
                "created_at": row.get("created_at"),
            })
        if row.get("answer"):
            turns.append({
                "role": "assistant",
                "content": row["answer"],
                "created_at": row.get("created_at"),
            })
    return turns or [dict(turn) for turn in local_turns]


def insert_message(session_id: str, user_id: str, role: str, content: str) -> None:
    if not session_id or not user_id or not content:
        return

    ensure_session(session_id, user_id)
    key = (session_id, user_id)

    if role == "user":
        PENDING_USER_MESSAGES[key] = content
        return

    question = PENDING_USER_MESSAGES.pop(key, "")
    if question:
        LOCAL_HISTORY.setdefault(session_id, []).append({
            "role": "user",
            "content": question,
            "created_at": _now_iso(),
        })
    LOCAL_HISTORY.setdefault(session_id, []).append({
        "role": "assistant",
        "content": content,
        "created_at": _now_iso(),
    })

    if not _enabled() or not _demo_uses_supabase():
        return

    payload = {
        "session_id": session_id,
        "question": question,
        "answer": content,
    }

    try:
        resp = requests.post(_url("chat_history"), json=payload, headers=_headers(), timeout=10)
        resp.raise_for_status()
    except requests.RequestException as exc:
        logger.warning("Supabase chat_history insert failed for %s: %s", session_id, exc)
