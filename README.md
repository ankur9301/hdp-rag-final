# HDP Medical RAG

Retrieval-Augmented Generation system for hypertensive disorders of pregnancy, including preeclampsia, eclampsia, HELLP syndrome, high blood pressure in pregnancy, and postpartum warning signs.

The project has two main parts:

1. Document ingestion: cleaned medical source text is embedded into a local Chroma vector database.
2. Chatbot API: FastAPI receives questions, uses chat/session context when available, retrieves relevant documents, and asks Gemini to generate a grounded answer with sources.

This is educational/demo software. It is not a substitute for professional medical advice.

## Main Features

- FastAPI backend with `/ask`
- Gemini answer generation through a local adapter that supports Vertex AI ADC and API-key fallback
- Chroma vector search with `sentence-transformers/all-MiniLM-L6-v2`
- Intent routing for greetings, off-topic questions, emergency language, and vague questions
- Query rewriting with optional user context
- Session-aware follow-up resolution for questions like "should I worry?"
- Optional user profile context from mock users, Supabase, or inline request data
- Optional chat history hydration from an internal chat-history API
- Streamlit test UI
- React/Vite demo chat frontend
- Dockerfile ready for Google Cloud Run

## Repository Layout

```text
.
|-- chroma_db_dual/                  # Local Chroma DB used by the API
|-- demo-frontend-chat-system/       # React/Vite chat UI for local demos
|-- src/
|   |-- main.py                      # FastAPI app and API routes
|   |-- chat_core.py                 # RAG pipeline, retrieval, reranking, prompting
|   |-- session.py                   # In-memory session history and follow-up resolution
|   |-- rewriter.py                  # Query rewrite and user-context expansion
|   |-- intent_classifier.py         # Early intent routing
|   |-- fallback.py                  # Smart fallback suggestions
|   |-- final_ingest.py              # Builds chroma_db_dual from scraped text folders
|   |-- chat_history_connector.py    # Reads prior turns from external chat-history API
|   |-- supabase_store.py            # Demo user/session persistence adapter
|   |-- user_context_connector.py    # Mock/Supabase user context resolver
|   `-- streamlit_frontend.py        # Streamlit test UI
|-- Dockerfile                       # Cloud Run backend image
|-- SETUP_GCP.md                     # Step-by-step Google Cloud setup
|-- requirements.txt
|-- supabase_rag_demo.sql
`-- .env.example
```

## Architecture

```text
Frontend / Streamlit / API client
        |
        v
FastAPI POST /ask
        |
        |-- optional user context
        |     |-- inline user_context payload
        |     |-- mock users
        |     `-- Supabase users_profile
        |
        |-- optional session history
        |     |-- internal chat-history API
        |     `-- Supabase demo fallback
        |
        v
Intent classifier
        |
        |-- greeting/off-topic/emergency/vague fallback
        `-- medical query continues
        |
        v
Session resolver
        |
        v
Hybrid query rewriter
        |
        v
Chroma retrieval + filtering + reranking
        |
        v
Context builder
        |
        v
Gemini grounded answer
        |
        v
Answer + sources + suggestions + latency
```

## How The RAG Pipeline Works

1. The user sends a question to `/ask`.
2. If `session_id` is present, the backend hydrates recent chat turns so follow-up questions can refer to previous messages.
3. If `use_context=true`, the backend adds patient-style context such as gestational week, trimester, due date, and blood pressure.
4. The intent classifier handles non-medical, emergency, greeting, and very vague inputs before retrieval.
5. The session resolver decides whether a message depends on earlier chat history.
6. The rewriter creates a better retrieval query, optionally adding pregnancy/user-context details.
7. Chroma retrieves candidate chunks from `chroma_db_dual`.
8. The pipeline filters bad chunks, reranks the remaining chunks, and builds a context window.
9. Gemini answers only from the retrieved context and returns source URLs.
10. If retrieval is weak or empty, a smart fallback suggests better questions.

## Scraping And Ingestion

The current repo includes the ingestion script, not a web scraper. The expected scraped text folders are:

```text
scraped_final_www_preeclampsia_org/
scraped_final_acog_womens_health/
scraped_final_www_acog_org/          # optional
```

`src/final_ingest.py` reads these folders, filters low-quality/off-topic/binary content, chunks accepted documents, embeds them, and writes:

```text
chroma_db_dual/
```

Rebuild the vector DB only when the scraped text changes or when `chroma_db_dual/` is missing:

```powershell
cd D:\HDP_RAG\hdp_rag_v4
.\venv\Scripts\Activate
python.exe -m src.final_ingest
```

For Cloud Run, `chroma_db_dual/` must exist before deploy because the Dockerfile copies it into the image.

## Gemini Authentication

The project supports two Gemini authentication modes.

Preferred mode for Google Cloud and ADC:

```env
GEMINI_AUTH_MODE=vertex_adc
GEMINI_VERTEX_PROJECT=hdp-rag-5
GEMINI_VERTEX_LOCATION=us-central1
GEMINI_MODEL=gemini-2.5-flash
```

Optional fallback mode for Gemini Developer API keys:

```env
# GEMINI_AUTH_MODE=api_key
# GOOGLE_API_KEY=your_gemini_api_key
# GEMINI_MODEL=models/gemini-2.5-flash
```

`vertex_adc` uses Application Default Credentials locally and the Cloud Run service account in production. This means no Gemini API key is required when ADC is configured.

## Environment Variables

Create `.env` from `.env.example` for local work:

```env
GEMINI_AUTH_MODE=vertex_adc
GEMINI_VERTEX_PROJECT=hdp-rag-5
GEMINI_VERTEX_LOCATION=us-central1
GEMINI_MODEL=gemini-2.5-flash
CHROMA_DIR=chroma_db_dual
USE_CACHE=true
USE_MOCK_USERS=true

SUPABASE_URL=https://your-project.supabase.co/rest/v1/
SUPABASE_ANON_KEY=your_supabase_anon_key
CHAT_HISTORY_API_URL=http://your-backend/api/v1/internal/rag/chat-history
CHAT_HISTORY_API_TIMEOUT=10
```

Notes:

- `GEMINI_AUTH_MODE=vertex_adc` is recommended.
- `GOOGLE_API_KEY` is only required if `GEMINI_AUTH_MODE=api_key`.
- `CHROMA_DIR=chroma_db_dual` is for local development.
- Cloud Run should use `CHROMA_DIR=/app/src/chroma_db_dual`.
- `USE_MOCK_USERS=true` is easiest for demos.
- `CHAT_HISTORY_API_URL` is optional but enables production-style chat-history hydration.

Check Gemini auth locally:

```powershell
python.exe check_gemini_auth.py
```

Expected:

```text
Auth mode: vertex_adc
<Gemini response text>
```

## API

### Health

```http
GET /
```

Response:

```json
{ "status": "healthy" }
```

### Ask

```http
POST /ask
```

Request:

```json
{
  "question": "headache and vomiting",
  "use_context": true,
  "user_context": {
    "age": 28,
    "gestational_week": 24,
    "trimester": "second",
    "days_until_due": 112,
    "bp_systolic": 118,
    "bp_diastolic": 76
  },
  "user_id": "alice_demo",
  "session_id": "chat-123"
}
```

Response:

```json
{
  "answer": "...",
  "sources": ["https://..."],
  "suggestions": null,
  "latency_total": 4.82,
  "latency_retrieval": 0.31,
  "latency_llm": 4.48,
  "cached": false
}
```

## Local Run

For the full local verification checklist, use [LOCAL_CHECK.md](./LOCAL_CHECK.md). It includes API-only checks, session follow-up checks, Streamlit, and the React frontend.

### Backend

```powershell
cd D:\HDP_RAG\hdp_rag_v4
.\venv\Scripts\Activate
pip install -r requirements.txt
python.exe -m uvicorn src.main:app --host 127.0.0.1 --port 8000
```

Open:

```text
http://127.0.0.1:8000/docs
```

### Streamlit UI

```powershell
cd D:\HDP_RAG\hdp_rag_v4
.\venv\Scripts\Activate
python.exe -m streamlit run src\streamlit_frontend.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
```

Open:

```text
http://127.0.0.1:8501
```

### React Demo Frontend

```powershell
cd D:\HDP_RAG\hdp_rag_v4\demo-frontend-chat-system
bun install
bun.exe node_modules\vite\bin\vite.js --host 127.0.0.1 --port 5173
```

Open:

```text
http://127.0.0.1:5173
```

## Google Cloud Deployment

Use [SETUP_GCP.md](./SETUP_GCP.md) for the full step-by-step Google Cloud Console and Cloud Shell deployment flow.

Recommended order:

1. Run [LOCAL_CHECK.md](./LOCAL_CHECK.md) first.
2. Confirm `/ask` works locally with the PowerShell `Invoke-RestMethod` API check.
3. Confirm the React frontend can send messages locally.
4. Deploy with [SETUP_GCP.md](./SETUP_GCP.md).
5. Test the Cloud Run URL with the same `/ask` request.

## Tests And Checks

```powershell
cd D:\HDP_RAG\hdp_rag_v4
.\venv\Scripts\Activate
python.exe -m py_compile src\main.py src\chat_core.py src\session.py src\rewriter.py
python.exe -m pytest src\test_rewriter.py src\test_fallback.py
```

Check vector DB count:

```powershell
python.exe check_db.py
```

## Safety Notes

- The assistant should cite retrieved sources where possible.
- Emergency or severe symptom language should be routed conservatively.
- This system is for demo and educational use, not diagnosis or treatment.
- Do not commit `.env` or API keys.
