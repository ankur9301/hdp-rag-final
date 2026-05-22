# user_context.py
# ---------------------------------------------------------
# Supabase user info fetcher → builds UserContext
# Production-safe: correct pregnancy + postpartum handling
#
# v4: No logic changes from v3.
# UserContext imported from rewriter (HybridRewriter v4).
# ---------------------------------------------------------

from __future__ import annotations

import os
import math
import requests
from datetime import date, datetime
from typing import Optional

from src.rewriter import UserContext


SUPABASE_URL      = os.getenv("SUPABASE_URL")
SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY")


# ─────────────────────────── HELPERS ───────────────────────────

def _parse_date(s: Optional[str]) -> Optional[date]:
    if not s:
        return None
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except Exception:
        return None


def _calc_age(dob: Optional[date]) -> Optional[int]:
    if not dob:
        return None
    today = date.today()
    return today.year - dob.year - (
        (today.month, today.day) < (dob.month, dob.day)
    )


def _trimester_from_week(week: Optional[int]) -> Optional[str]:
    if week is None:
        return None
    if week <= 13:
        return "first"
    if week <= 27:
        return "second"
    return "third"


# ─────────────────────────── SUPABASE FETCH ───────────────────────────

def fetch_user_row_by_full_name(full_name: str) -> Optional[dict]:
    """
    Fetch a single user row from Supabase by full_name.
    Returns None if user not found.
    Raises RuntimeError if env vars missing, HTTPError on API failure.
    """
    if not SUPABASE_URL or not SUPABASE_ANON_KEY:
        raise RuntimeError(
            "SUPABASE_URL and SUPABASE_ANON_KEY must be set in environment."
        )

    url = f"{SUPABASE_URL}/rest/v1/users"
    params = {
        "full_name": f"eq.{full_name}",
        "select":    "full_name,date_of_birth,pregnancy_due_date",
        "limit":     "1",
    }
    headers = {
        "apikey":        SUPABASE_ANON_KEY,
        "Authorization": f"Bearer {SUPABASE_ANON_KEY}",
    }

    r = requests.get(url, params=params, headers=headers, timeout=15)
    r.raise_for_status()

    rows = r.json()
    return rows[0] if rows else None


# ─────────────────────────── CONTEXT BUILDER ───────────────────────────

def fetch_user_context_by_full_name(full_name: str) -> Optional[UserContext]:
    """
    Fetch user row and build a UserContext for the query rewriter.

    Pregnancy vs postpartum decision table:

    ┌──────────────────────────────────────────────────────────┐
    │ Situation                    │ What gets set             │
    ├──────────────────────────────┼───────────────────────────┤
    │ Due date > 21 days away      │ gest_week, trimester,     │
    │                              │ days_until_due            │
    │ Due date ≤ 21 days away      │ same → "near due date"    │
    │ Due date is today (0 days)   │ same → "near due date"    │
    │ 1–42 days past due           │ days_until_due negative,  │
    │                              │ NO gest_week → "postpartum│
    │                              │ period"                   │
    │ > 42 days past due           │ days_until_due negative,  │
    │                              │ NO gest_week → "after     │
    │                              │ delivery"                 │
    │ No due date in DB            │ all pregnancy fields None │
    └──────────────────────────────┴───────────────────────────┘
    """
    row = fetch_user_row_by_full_name(full_name)
    if not row:
        return None

    dob = _parse_date(row.get("date_of_birth"))
    due = _parse_date(row.get("pregnancy_due_date"))

    age = _calc_age(dob)

    days_until_due: Optional[int] = None
    gest_week: Optional[int]      = None
    trimester: Optional[str]      = None

    if due:
        today          = date.today()
        days_until_due = (due - today).days

        if days_until_due >= 0:
            weeks_remaining = int(math.ceil(days_until_due / 7.0))
            gest_week       = max(1, min(45, 40 - weeks_remaining))
            trimester       = _trimester_from_week(gest_week)
        else:
            gest_week = None
            trimester = None

    return UserContext(
        age=age,
        gestational_week=gest_week,
        trimester=trimester,
        days_until_due=days_until_due,
    )

