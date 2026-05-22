# main.py
# ---------------------------------------------------------
# FastAPI entry point for HDP Medical RAG
#
# API contract:
#   use_context=False (default) → user_context ignored entirely
#   use_context=True + no user_context → auto-fallback to False
#   session_id (optional) → enables multi-turn conversation memory
# ---------------------------------------------------------

import os
import threading
import uuid
from typing import Optional

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.chat_core import build_rag, answer_question, hydrate_session_history
from src.chat_history_connector import fetch_chat_history
from src.rewriter import UserContext
from src.supabase_store import (
    create_session,
    create_user_profile,
    insert_message,
    list_sessions,
    list_users,
)
from src.user_context_connector import resolve_user_context

app = FastAPI(title="HDP Medical RAG API")

allowed_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:8501",
    "http://127.0.0.1:8501",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

retriever = None
chain = None
rag_lock = threading.Lock()

USE_CACHE = os.getenv("USE_CACHE", "true").lower() == "true"


# ─────────────────────────── RAG Loader ───────────────────────────

def ensure_rag_loaded():
    global retriever, chain
    if retriever is None or chain is None:
        with rag_lock:
            if retriever is None or chain is None:
                print("Loading RAG...", flush=True)
                retriever, chain = build_rag()
                print("RAG Loaded", flush=True)


# ─────────────────────────── Request Models ───────────────────────────

class UserContextInput(BaseModel):
    """
    All fields optional.
    None / 0 values are treated as 'not provided' inside the rewriter.
    days_until_due < 0 means postpartum.
    """
    age: Optional[int] = None
    gestational_week: Optional[int] = None
    trimester: Optional[str] = None       # "first" | "second" | "third"
    days_until_due: Optional[int] = None  # negative = postpartum
    bp_systolic: Optional[int] = None
    bp_diastolic: Optional[int] = None


class AskRequest(BaseModel):
    question: str
    use_context: bool = False
    user_context: Optional[UserContextInput] = None
    user_id: Optional[str] = None         # looked up via user_context_connector
    session_id: Optional[str] = None      # enables multi-turn conversation memory


class CreateDemoUserRequest(BaseModel):
    full_name: str


class CreateDemoSessionRequest(BaseModel):
    user_id: str


# ─────────────────────────── Health Check ───────────────────────────

@app.get("/")
def health():
    return {"status": "healthy"}


@app.get("/debug/vector-db")
def debug_vector_db():
    db_dir = os.getenv("CHROMA_DIR", os.path.join(os.path.dirname(__file__), "chroma_db_dual"))
    files = []
    if os.path.isdir(db_dir):
        for root, _, names in os.walk(db_dir):
            for name in names[:50]:
                path = os.path.join(root, name)
                files.append({
                    "path": os.path.relpath(path, db_dir),
                    "size": os.path.getsize(path),
                })

    count = None
    error = None
    try:
        from langchain_chroma import Chroma
        from langchain_huggingface import HuggingFaceEmbeddings

        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        db = Chroma(persist_directory=db_dir, embedding_function=embeddings)
        count = db._collection.count()
    except Exception as exc:
        error = str(exc)

    return {
        "CHROMA_DIR": db_dir,
        "exists": os.path.exists(db_dir),
        "is_dir": os.path.isdir(db_dir),
        "files": files[:50],
        "collection_count": count,
        "error": error,
    }


@app.get("/demo/users")
def demo_users():
    return {"users": list_users()}


@app.post("/demo/users")
def demo_create_user(req: CreateDemoUserRequest):
    user = create_user_profile(req.full_name)
    if not user:
        return {"user": None, "error": "Could not create user"}
    return {"user": user}


@app.get("/demo/sessions/{user_id}")
def demo_sessions(user_id: str):
    return {"sessions": list_sessions(user_id)}


@app.post("/demo/sessions")
def demo_create_session(req: CreateDemoSessionRequest):
    session = create_session(req.user_id, session_id=f"sess_{uuid.uuid4().hex[:12]}")
    return {"session": session}


@app.get("/demo/messages/{session_id}")
def demo_messages(session_id: str, user_id: Optional[str] = Query(default=None)):
    messages, source = fetch_chat_history(session_id, user_id=user_id)
    return {"messages": messages, "source": source}


# ─────────────────────────── Main Endpoint ───────────────────────────

@app.post("/ask")
def ask_question(req: AskRequest):
    ensure_rag_loaded()

    # ── Resolve context: user_id lookup takes priority over inline fields ──
    # Path A: user_id provided → look up in connector (mock or real backend)
    # Path B: inline user_context fields provided → use as-is
    # Path C: neither → no personalisation
    ctx = None

    if req.use_context and req.user_id:
        ctx = resolve_user_context(req.user_id)
        if ctx:
            print(f"Context loaded for user_id={req.user_id}", flush=True)
        else:
            print(f"No context found for user_id={req.user_id}", flush=True)

    elif req.use_context and req.user_context:
        ctx = UserContext(
            age=req.user_context.age,
            gestational_week=req.user_context.gestational_week,
            trimester=req.user_context.trimester,
            days_until_due=req.user_context.days_until_due,
            bp_systolic=req.user_context.bp_systolic,
            bp_diastolic=req.user_context.bp_diastolic,
        )

    elif req.use_context and not req.user_context:
        print("use_context=True but no user_context provided — no personalisation", flush=True)

    elif req.user_id and not req.use_context:
        print(f"use_context=False — skipped user context for user_id={req.user_id}", flush=True)

    if req.session_id:
        turns, history_source = fetch_chat_history(req.session_id, user_id=req.user_id)
        hydrated = hydrate_session_history(req.session_id, turns)
        if hydrated:
            print(f"Hydrated {hydrated} session turns from {history_source}", flush=True)
        elif history_source == "none":
            print(f"No persisted session history found for session_id={req.session_id}", flush=True)
        else:
            print(f"Session history from {history_source} already loaded in memory", flush=True)

    # ── Run RAG ──
    result = answer_question(
        question=req.question,
        retriever=retriever,
        chain=chain,
        user_context=ctx,
        session_id=req.session_id,
        use_cache=USE_CACHE,
        debug=True,
    )

    if req.session_id and req.user_id:
        insert_message(req.session_id, req.user_id, "user", req.question)
        insert_message(req.session_id, req.user_id, "assistant", result.answer)

    return {
        "answer": result.answer,
        "sources": result.sources,
        "suggestions": result.suggestions,
        "latency_total": result.latency_total,
        "latency_retrieval": result.latency_retrieval,
        "latency_llm": result.latency_llm,
        "cached": result.used_cached,
    }
