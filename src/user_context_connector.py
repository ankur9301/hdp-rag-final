# user_context_connector.py
# ---------------------------------------------------------
# User Context Connector — Boilerplate
#
# This module bridges the RAG chatbot with the app's user
# data. It is currently in MOCK MODE — user contexts are
# hardcoded for testing.
#
# When the app backend is ready, swap the mock section for
# the real backend fetch (marked clearly below).
#
# Flow:
#   1. Frontend sends session_id / user_id in the /ask request
#   2. This module fetches user profile → builds UserContext
#   3. UserContext is passed to answer_question() for
#      personalised query rewriting and LLM context hints
# ---------------------------------------------------------

from __future__ import annotations

import os
import logging
from typing import Optional

import requests

from src.rewriter import UserContext
from src.supabase_store import fetch_user_context as fetch_user_context_from_supabase

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────
# SECTION 1 — MOCK USER PROFILES (active while testing)
#
# Replace these with real data fetched from your backend.
# Keys are user_ids that the frontend will send.
# ─────────────────────────────────────────────────────────

MOCK_USERS: dict[str, UserContext] = {
    # ── Active pregnancy: 32 weeks, third trimester, normal BP ──
    "user_pregnant_32wk": UserContext(
        age=28,
        gestational_week=32,
        trimester="third",
        days_until_due=56,
        bp_systolic=None,
        bp_diastolic=None,
    ),

    # ── Active pregnancy: 20 weeks, elevated BP (hypertension threshold) ──
    "user_pregnant_20wk_htn": UserContext(
        age=32,
        gestational_week=20,
        trimester="second",
        days_until_due=140,
        bp_systolic=145,
        bp_diastolic=92,
    ),

    # ── Active pregnancy: 36 weeks, SEVERE-range BP (emergency) ──
    "user_pregnant_36wk_severe_bp": UserContext(
        age=29,
        gestational_week=36,
        trimester="third",
        days_until_due=28,
        bp_systolic=165,
        bp_diastolic=112,
    ),

    # ── Early postpartum: 10 days after delivery ──
    "user_postpartum_10d": UserContext(
        age=30,
        gestational_week=None,   # postpartum — no gestational week
        trimester=None,
        days_until_due=-10,      # negative = postpartum
        bp_systolic=None,
        bp_diastolic=None,
    ),

    # ── Late postpartum: 50 days after delivery ──
    "user_postpartum_50d": UserContext(
        age=27,
        gestational_week=None,
        trimester=None,
        days_until_due=-50,
        bp_systolic=None,
        bp_diastolic=None,
    ),

    # ── No pregnancy context (anonymous / general user) ──
    "user_anonymous": UserContext(),

    # Frontend seeded demo users.
    "demo_1": UserContext(
        age=28,
        gestational_week=24,
        trimester="second",
        days_until_due=112,
        bp_systolic=118,
        bp_diastolic=76,
    ),

    "demo_2": UserContext(
        age=29,
        gestational_week=None,
        trimester="postpartum",
        days_until_due=-10,
        bp_systolic=135,
        bp_diastolic=85,
    ),

    "alice_demo": UserContext(
        age=28,
        gestational_week=24,
        trimester="second",
        days_until_due=112,
        bp_systolic=118,
        bp_diastolic=76,
        has_hypertension=False,
    ),

    "bob_demo": UserContext(
        age=29,
        gestational_week=None,
        trimester=None,
        days_until_due=-10,
        bp_systolic=152,
        bp_diastolic=96,
        has_hypertension=True,
    ),

    # Frontend free-typed demo user.
    "aryan": UserContext(
        age=31,
        gestational_week=32,
        trimester="third",
        days_until_due=56,
        bp_systolic=146,
        bp_diastolic=94,
        has_hypertension=True,
    ),
}


def get_mock_user_context(user_id: str) -> Optional[UserContext]:
    """
    Return a hardcoded UserContext for the given user_id.
    Returns None if user_id is not in the mock table.
    """
    ctx = MOCK_USERS.get(user_id)
    if ctx is None:
        logger.warning("Mock user_id '%s' not found — returning no context.", user_id)
    return ctx


# ─────────────────────────────────────────────────────────
# SECTION 2 — REAL BACKEND CONNECTOR (plug in when ready)
#
# Replace the function body below with a real HTTP call to
# your app backend. The contract is:
#   Input:  user_id (string)
#   Output: UserContext | None
#
# TODO: implement when app backend API is available
# ─────────────────────────────────────────────────────────

# Your app backend base URL — set this in .env
APP_BACKEND_URL = os.getenv("APP_BACKEND_URL", "")   # e.g. https://api.yourapp.com


def fetch_user_context_from_backend(user_id: str) -> Optional[UserContext]:
    """
    Fetch user profile from the app backend and build a UserContext.

    Expected backend endpoint:
        GET {APP_BACKEND_URL}/users/{user_id}/pregnancy-profile

    Expected response JSON:
        {
            "user_id": "...",
            "age": 29,
            "gestational_week": 32,         // null if postpartum
            "trimester": "third",           // null if postpartum
            "days_until_due": 56,           // negative if postpartum
            "bp_systolic": 145,             // null if not measured
            "bp_diastolic": 92,             // null if not measured
            "has_hypertension": true        // null if unknown
        }

    Returns None if the user is not found or the request fails.
    """
    if not APP_BACKEND_URL:
        logger.debug("APP_BACKEND_URL not set — skipping backend fetch.")
        return None

    url = f"{APP_BACKEND_URL}/users/{user_id}/pregnancy-profile"
    try:
        resp = requests.get(url, timeout=5, headers={
            "X-Internal-Token": os.getenv("APP_BACKEND_SECRET", ""),
        })
        if resp.status_code == 404:
            logger.info("User %s not found in backend.", user_id)
            return None
        resp.raise_for_status()
        data = resp.json()
        return UserContext(
            age=data.get("age"),
            gestational_week=data.get("gestational_week"),
            trimester=data.get("trimester"),
            days_until_due=data.get("days_until_due"),
            bp_systolic=data.get("bp_systolic"),
            bp_diastolic=data.get("bp_diastolic"),
            has_hypertension=data.get("has_hypertension"),
        )
    except requests.RequestException as exc:
        logger.warning("Backend fetch failed for user %s: %s", user_id, exc)
        return None


# ─────────────────────────────────────────────────────────
# SECTION 3 — UNIFIED RESOLVER
#
# This is what the rest of the code calls.
# Flip USE_MOCK_USERS to False when the backend is live.
# ─────────────────────────────────────────────────────────

USE_MOCK_USERS = os.getenv("USE_MOCK_USERS", "true").lower() == "true"


def resolve_user_context(user_id: Optional[str]) -> Optional[UserContext]:
    """
    Main entry point. Returns a UserContext for the given user_id, or None.

    Behaviour:
      - USE_MOCK_USERS=true  (default) → reads from MOCK_USERS dict above
      - USE_MOCK_USERS=false           → calls the real app backend

    Used by the /ask endpoint when the caller passes user_id instead of
    (or in addition to) inline user_context fields.
    """
    if not user_id:
        return None

    if USE_MOCK_USERS:
        ctx = get_mock_user_context(user_id)
        if ctx:
            logger.debug("Mock context loaded for user_id='%s'", user_id)
            return ctx

        # Allows local testing with Supabase-backed users while keeping mock
        # users enabled for the built-in demo accounts.
        ctx = fetch_user_context_from_supabase(user_id)
        if ctx:
            logger.debug("Supabase context loaded for user_id='%s'", user_id)
        return ctx

    ctx = fetch_user_context_from_backend(user_id)
    if ctx:
        logger.debug("Backend context loaded for user_id='%s'", user_id)
        return ctx

    ctx = fetch_user_context_from_supabase(user_id)
    if ctx:
        logger.debug("Supabase context loaded for user_id='%s'", user_id)
    return ctx
