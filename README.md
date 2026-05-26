# HDP Medical RAG

HDP Medical RAG is a Retrieval-Augmented Generation system focused on hypertensive disorders of pregnancy. It answers questions about topics such as preeclampsia, eclampsia, HELLP syndrome, high blood pressure during pregnancy, postpartum warning signs, headache, vomiting, swelling, and vision changes.

The project started as a simple RAG chatbot and has grown into a more complete demo system with query rewriting, session-aware follow-up handling, optional patient context, source-grounded answers, a FastAPI backend, Streamlit testing UI, React chat frontend, and Google Cloud Run deployment.

This is educational/demo software. It is not a medical device and is not a substitute for care from a qualified clinician.

## What This Project Does

| Area | Description |
| --- | --- |
| Medical scope | Hypertensive disorders of pregnancy and related warning signs |
| Retrieval | Uses a local Chroma vector database built from cleaned medical source text |
| Answer generation | Uses Gemini to write concise answers grounded in retrieved documents |
| Context handling | Can use chat history, session state, gestational week, trimester, due date, and blood pressure |
| Interfaces | FastAPI, Streamlit, and a React/Vite demo chat frontend |
| Deployment | Runs locally or on Google Cloud Run with Vertex AI ADC authentication |

## Project Evolution

The system was built in stages so each layer could be tested independently.

| Stage | What Changed | Why It Matters |
| --- | --- | --- |
| Simple RAG | FastAPI endpoint, Chroma retrieval, Gemini answer generation | Proved that medical documents could be retrieved and cited |
| Query rewriting | Added deterministic rewrite rules for short, vague, and red-flag questions | Helped queries like `headache`, `swelling`, or `vision issue` retrieve pregnancy-specific material |
| Pregnancy context | Added optional user context such as trimester, gestational week, postpartum state, and BP | Makes retrieval and final answers more relevant to the patient scenario |
| Safety routing | Added intent handling for greetings, off-topic text, emergencies, and vague inputs | Keeps the chatbot from forcing weak RAG answers when the input is not suitable |
| Filtering and reranking | Added document filtering, source authority weighting, reranking, and fallback suggestions | Reduces irrelevant chunks and improves answer quality |
| Session awareness | Added follow-up resolution for messages such as `should I worry?` or `is it dangerous?` | Lets a chat window behave like a conversation instead of isolated API calls |
| Demo persistence | Added local demo users/sessions plus optional Supabase adapters | Makes the frontend usable for demos while leaving a path for production storage |
| Cloud deployment | Added Docker and Cloud Run setup using Vertex AI ADC | Removes the need for Gemini API keys in production |

## Architecture

```text
Client / Streamlit / React frontend
        |
        v
FastAPI POST /ask
        |
        |-- optional user context
        |     |-- inline user_context payload
        |     |-- mock/demo users
        |     `-- Supabase users_profile adapter
        |
        |-- optional chat history
        |     |-- in-memory local session turns
        |     |-- demo storage adapter
        |     `-- external chat-history API
        |
        v
Intent classifier
        |
        |-- greeting / off-topic / emergency / vague fallback
        `-- medical query continues
        |
        v
Session resolver
        |
        v
Hybrid query rewriter
        |
        v
Chroma retrieval
        |
        v
Filtering + reranking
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

## Main Components

| File | Responsibility |
| --- | --- |
| `src/main.py` | FastAPI app, `/ask`, demo endpoints, debug endpoints |
| `src/chat_core.py` | Main RAG pipeline: retrieval, reranking, context building, Gemini call |
| `src/intent_classifier.py` | Early intent routing for medical, vague, greeting, emergency, and off-topic inputs |
| `src/session.py` | In-memory chat turns and follow-up resolution |
| `src/rewriter.py` | Query rewriting and user-context expansion |
| `src/fallback.py` | Smart fallback messages and suggested questions |
| `src/gemini_adapter.py` | Gemini wrapper supporting Vertex ADC and API-key fallback |
| `src/user_context_connector.py` | Mock/Supabase-style user profile context resolver |
| `src/chat_history_connector.py` | Optional external chat-history API integration |
| `src/supabase_store.py` | Demo user/session/message storage adapter |
| `src/final_ingest.py` | Builds the Chroma DB from cleaned scraped text |
| `src/streamlit_frontend.py` | Streamlit test UI |
| `demo-frontend-chat-system/` | React/Vite chat frontend |

## Repository Layout

```text
.
|-- chroma_db_dual/                  # Local Chroma vector database
|-- demo-frontend-chat-system/       # React/Vite demo chat UI
|-- src/
|   |-- main.py                      # FastAPI app and routes
|   |-- chat_core.py                 # Main RAG pipeline
|   |-- session.py                   # Session memory and follow-up resolution
|   |-- rewriter.py                  # Query rewrite logic
|   |-- intent_classifier.py         # Early routing for input type
|   |-- fallback.py                  # Smart fallback suggestions
|   |-- final_ingest.py              # Builds chroma_db_dual
|   |-- gemini_adapter.py            # Gemini auth/model wrapper
|   |-- chat_history_connector.py    # External chat-history connector
|   |-- supabase_store.py            # Demo storage adapter
|   |-- user_context_connector.py    # User context resolver
|   `-- streamlit_frontend.py        # Streamlit UI
|-- Dockerfile                       # Cloud Run backend image
|-- LOCAL_CHECK.md                   # Local testing checklist
|-- SETUP_GCP.md                     # Google Cloud Run setup
|-- requirements.txt
|-- supabase_rag_demo.sql
`-- .env.example
```

## Query Rewriting

The rewriter exists to improve retrieval, not to change the user-facing question. It creates a better search query for Chroma while the final Gemini answer is still grounded in the retrieved context and the effective user question.

The current system uses deterministic rules with optional LLM support and validation. If an LLM rewrite is too short, malformed, or unsafe, the backend falls back to deterministic rewriting.

| Rewrite Case | Example Input | Retrieval Query Direction |
| --- | --- | --- |
| Short symptom | `headache` | `headache in pregnancy` |
| Red flag symptom | `vomiting and vision issue` | Adds warning-sign/preeclampsia framing |
| Pregnancy context | User is 24 weeks pregnant | Adds `24 weeks pregnant`, trimester, and relevant BP context when enabled |
| Postpartum context | `days_until_due < 0` | Uses postpartum framing instead of gestational week |
| Follow-up | `should I worry?` | Resolves against the active session topic when history is available |

Important behavior:

- `use_context=false` means patient-style profile context is not injected.
- `session_id` still matters for chat continuity.
- `use_context=true` lets the API use inline `user_context` or a known `user_id`.
- Postpartum context takes priority over gestational-week wording.
- The system avoids using a broken LLM rewrite if validation fails.

## Retrieval And Answer Generation

The vector database is stored in `chroma_db_dual/` and is queried with `sentence-transformers/all-MiniLM-L6-v2`.

| Setting | Current Role |
| --- | --- |
| Vector store | Chroma |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Candidate retrieval | Similarity search with score threshold |
| Default candidate count | 8 |
| Re-ranked docs | Top 5 |
| Context budget | 5000 characters |
| Answer model | Gemini, normally `gemini-2.5-flash` |

The answer prompt instructs Gemini to use the retrieved context and include sources. If retrieval is empty or weak, the system returns a fallback with better suggested questions instead of pretending it found a reliable answer.

## Source Collection And Ingestion

The repository includes the ingestion script, not the full scraping pipeline. The expected source folders are cleaned text exports from trusted medical sites:

```text
scraped_final_www_preeclampsia_org/
scraped_final_acog_womens_health/
scraped_final_www_acog_org/          # optional
```

`src/final_ingest.py`:

1. Reads accepted text files from the scraped folders.
2. Filters blocked, binary, low-quality, and off-topic content.
3. Splits documents into chunks.
4. Embeds chunks.
5. Writes the local Chroma DB to `chroma_db_dual/`.

Rebuild the vector database only when scraped content changes or when `chroma_db_dual/` is missing:

```powershell
cd D:\HDP_RAG\hdp_rag_v4
.\venv\Scripts\Activate
python.exe -m src.final_ingest
```

For Cloud Run, `chroma_db_dual/` must exist before deployment. The current deployment copies the database into the Docker image. It does not mount the vector database from Google Cloud Storage.

## API

### Health

```http
GET /
```

Expected response:

```json
{ "status": "healthy" }
```

### Ask

```http
POST /ask
```

Example request:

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

Example response shape:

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

For PowerShell testing, prefer `Invoke-RestMethod` over raw `curl.exe` JSON strings:

```powershell
Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/ask" `
  -Method POST `
  -ContentType "application/json" `
  -Body '{"question":"What is preeclampsia?","use_context":false}'
```

## Chat History And User Context

The API supports both local demo behavior and production-style integration.

| Input | Purpose |
| --- | --- |
| `session_id` | Groups turns in the same chat window |
| `user_id` | Looks up demo/mock/Supabase-style user context |
| `use_context` | Controls whether patient-style profile context is used |
| `user_context` | Lets the caller pass profile context directly |

External chat history can be connected through:

```env
CHAT_HISTORY_API_URL=http://your-backend/api/v1/internal/rag/chat-history
CHAT_HISTORY_API_TIMEOUT=10
```

The expected external history call is:

```bash
GET /api/v1/internal/rag/chat-history?chat_id=<chat_id>&user_id=<user_id>
```

For demos, `DEMO_STORAGE_MODE=local` keeps the frontend usable without a database. Supabase can be enabled later by switching storage mode and providing `SUPABASE_URL` and `SUPABASE_ANON_KEY`.

## Gemini Authentication

The recommended mode is Vertex AI with Application Default Credentials:

```env
GEMINI_AUTH_MODE=vertex_adc
GEMINI_VERTEX_PROJECT=hdp-rag-5
GEMINI_VERTEX_LOCATION=us-central1
GEMINI_MODEL=gemini-2.5-flash
```

This is the preferred setup for Cloud Run because the service account handles authentication. No Gemini API key is needed.

The API-key fallback is still supported for development:

```env
# GEMINI_AUTH_MODE=api_key
# GOOGLE_API_KEY=your_gemini_api_key
# GEMINI_MODEL=models/gemini-2.5-flash
```

Check Gemini locally:

```powershell
python.exe check_gemini_auth.py
```

Expected output includes:

```text
Auth mode: vertex_adc
Gemini ADC works.
```

## Environment Variables

Create `.env` from `.env.example`.

```env
GEMINI_AUTH_MODE=vertex_adc
GEMINI_VERTEX_PROJECT=hdp-rag-5
GEMINI_VERTEX_LOCATION=us-central1
GEMINI_MODEL=gemini-2.5-flash

CHROMA_DIR=chroma_db_dual
USE_CACHE=true
USE_MOCK_USERS=true
DEMO_STORAGE_MODE=local

# Optional integrations
SUPABASE_URL=https://your-project.supabase.co/rest/v1/
SUPABASE_ANON_KEY=your_supabase_anon_key
CHAT_HISTORY_API_URL=http://your-backend/api/v1/internal/rag/chat-history
CHAT_HISTORY_API_TIMEOUT=10
```

Cloud Run should use:

```env
CHROMA_DIR=/app/src/chroma_db_dual
```

## Local Development

Use [LOCAL_CHECK.md](./LOCAL_CHECK.md) for the complete local checklist. It includes API-only testing, session follow-up checks, Streamlit, and the React frontend.

Backend:

```powershell
cd D:\HDP_RAG\hdp_rag_v4
.\venv\Scripts\Activate
pip install -r requirements.txt
python.exe -m uvicorn src.main:app --host 127.0.0.1 --port 8000
```

Streamlit:

```powershell
cd D:\HDP_RAG\hdp_rag_v4
.\venv\Scripts\Activate
python.exe -m streamlit run src\streamlit_frontend.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
```

React frontend:

```powershell
cd D:\HDP_RAG\hdp_rag_v4\demo-frontend-chat-system
bun install
bun.exe node_modules\vite\bin\vite.js --host 127.0.0.1 --port 5173
```

## Google Cloud Deployment

Use [SETUP_GCP.md](./SETUP_GCP.md) for the current Cloud Run setup.

The current production-style path is:

1. Authenticate with Google Cloud ADC.
2. Use Vertex AI Gemini through `GEMINI_AUTH_MODE=vertex_adc`.
3. Build and deploy the backend with Cloud Run.
4. Copy `chroma_db_dual/` into the Docker image.
5. Verify `/debug/vector-db`.
6. Verify `/ask` against the Cloud Run URL.

The Cloud Run environment variable string must be quoted in PowerShell so variables do not get merged into `CHROMA_DIR`.

## Useful Checks

Compile core Python files:

```powershell
python.exe -m py_compile src\main.py src\chat_core.py src\session.py src\rewriter.py
```

Run focused tests:

```powershell
python.exe -m pytest src\test_rewriter.py src\test_fallback.py
```

Check vector DB size/count:

```powershell
python.exe check_db.py
```

Check Cloud Run vector DB:

```powershell
Invoke-RestMethod `
  -Uri "https://YOUR-CLOUD-RUN-URL/debug/vector-db" `
  -Method GET
```

## Safety And Limitations

- The system should cite retrieved sources whenever it gives medical information.
- Emergency or severe symptom language should be handled conservatively.
- A normal blood pressure value does not automatically make warning symptoms safe.
- If retrieval is weak, the system should fall back instead of inventing unsupported claims.
- The current demo storage is not a production authentication system.
- Do not commit `.env`, API keys, access tokens, or private credentials.

## Roadmap

Useful next improvements:

- Add a small evaluation set for follow-up questions and red-flag symptoms.
- Track retrieval quality by query type.
- Replace local demo storage with a production database/session service.
- Add frontend authentication when moving beyond demo users.
- Add CI checks for ingestion, API shape, and frontend build.
