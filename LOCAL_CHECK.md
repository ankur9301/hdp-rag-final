# Local Setup And Verification

Use this guide before deploying to Google Cloud. It proves the RAG backend, API response, Streamlit UI, and React chat frontend all work locally.

## 1. Open The Project

PowerShell:

```powershell
cd D:\HDP_RAG\hdp_rag_v4
```

Check the important files exist:

```powershell
Test-Path .env
Test-Path chroma_db_dual
Test-Path src\main.py
Test-Path demo-frontend-chat-system
```

Expected:

```text
True
True
True
True
```

## 2. Create Or Check `.env`

Your `.env` should have at least:

```env
GEMINI_AUTH_MODE=vertex_adc
GEMINI_VERTEX_PROJECT=hdp-rag-5
GEMINI_VERTEX_LOCATION=us-central1
GEMINI_MODEL=gemini-2.5-flash
CHROMA_DIR=chroma_db_dual
USE_CACHE=true
USE_MOCK_USERS=true
```

Optional API-key fallback template:

```env
# GEMINI_AUTH_MODE=api_key
# GOOGLE_API_KEY=your_gemini_api_key
# GEMINI_MODEL=models/gemini-2.5-flash
```

Optional:

```env
SUPABASE_URL=https://your-project.supabase.co/rest/v1/
SUPABASE_ANON_KEY=your_supabase_anon_key
CHAT_HISTORY_API_URL=http://your-backend/api/v1/internal/rag/chat-history
CHAT_HISTORY_API_TIMEOUT=10
```

Do not commit `.env`.

## 3. Check ADC And Gemini

Make sure your active Google Cloud project is the project you want to bill/use:

```powershell
gcloud config get-value project
```

Expected for your current setup:

```text
hdp-rag-5
```

Check Application Default Credentials:

```powershell
gcloud auth application-default print-access-token
```

If this prints a token, ADC exists.

Check Gemini through the project code:

```powershell
.\venv\Scripts\Activate
python.exe check_gemini_auth.py
```

Expected:

```text
Auth mode: vertex_adc
<Gemini response text>
```

If this works, Gemini, ADC, billing project, and Vertex access are working for local Python.

## 4. Activate Python Environment

```powershell
.\venv\Scripts\Activate
```

If the venv does not exist:

```powershell
python -m venv venv
.\venv\Scripts\Activate
pip install -r requirements.txt
```

## 5. Check The Vector DB

```powershell
python.exe check_db.py
```

Expected:

```text
COUNT: <some number greater than 0>
```

If count is zero or the DB is missing, rebuild:

```powershell
python.exe -m src.final_ingest
```

Only rebuild if the scraped source folders are present.

## 6. Run Backend API

Terminal 1:

```powershell
cd D:\HDP_RAG\hdp_rag_v4
.\venv\Scripts\Activate
python.exe -m uvicorn src.main:app --host 127.0.0.1 --port 8000
```

Keep this terminal open.

Open API docs:

```text
http://127.0.0.1:8000/docs
```

## 7. Check Backend Health

Terminal 2:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/" -Method GET
```

Expected:

```json
{"status":"healthy"}
```

## 8. Check RAG With API Only

Basic question:

```powershell
Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/ask" `
  -Method POST `
  -ContentType "application/json" `
  -Body '{"question":"What is preeclampsia?","use_context":false}'
```

Expected:

- JSON response
- `answer` is not empty
- `sources` contains one or more URLs when retrieval works
- backend terminal shows `RAG PIPELINE`

PowerShell note:

- Prefer `Invoke-RestMethod` for local JSON tests.
- `curl.exe -d "{\"question\":\"...\"}"` often breaks in PowerShell because quotes are parsed before curl receives them.
- In Cloud Shell or bash, the `curl` examples in `SETUP_GCP.md` are fine.

## 9. Check Context-Aware API

```powershell
$body = @{
  question = "headache and vomiting"
  use_context = $true
  user_context = @{
    age = 28
    gestational_week = 24
    trimester = "second"
    days_until_due = 112
    bp_systolic = 118
    bp_diastolic = 76
  }
  session_id = "local-test-1"
} | ConvertTo-Json -Depth 5

Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/ask" `
  -Method POST `
  -ContentType "application/json" `
  -Body $body
```

Expected in backend logs:

```text
Used user context? : True
```

The answer should mention the symptoms in pregnancy and use retrieved sources.

## 10. Check Session Follow-Up

Use the same `session_id`.

First message:

```powershell
Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/ask" `
  -Method POST `
  -ContentType "application/json" `
  -Body '{"question":"headache and vomiting","use_context":false,"session_id":"followup-test-1"}'
```

Follow-up:

```powershell
Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/ask" `
  -Method POST `
  -ContentType "application/json" `
  -Body '{"question":"should I be worried?","use_context":false,"session_id":"followup-test-1"}'
```

Expected in backend logs:

```text
Needed resolution? : YES
```

The answer should be about the previous topic, not a random generic worry question.

## 11. Check External Chat History API Hydration

If `CHAT_HISTORY_API_URL` is configured, test with a real `user_id` and `session_id`.

Important:

```text
session_id is forwarded as chat_id
```

Example:

```powershell
Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/ask" `
  -Method POST `
  -ContentType "application/json" `
  -Body '{"question":"should I be worried?","use_context":false,"user_id":"60264d18-9ac1-4287-a3ac-cd7d2be4b3d9","session_id":"1"}'
```

Expected in backend logs:

```text
Hydrated ... session turns from internal chat-history API
```

If it says no persisted history found, check:

- `CHAT_HISTORY_API_URL`
- `user_id`
- `session_id`
- whether the external API is reachable

## 12. Run Streamlit UI

Terminal 3:

```powershell
cd D:\HDP_RAG\hdp_rag_v4
.\venv\Scripts\Activate
python.exe -m streamlit run src\streamlit_frontend.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
```

Open:

```text
http://127.0.0.1:8501
```

Ask:

```text
What is preeclampsia?
```

Expected:

- Streamlit shows an answer
- backend terminal receives `/ask`
- backend terminal shows retrieved docs and sources

## 13. Run React Chat Frontend

Terminal 4:

```powershell
cd D:\HDP_RAG\hdp_rag_v4\demo-frontend-chat-system
bun install
bun.exe node_modules\vite\bin\vite.js --host 127.0.0.1 --port 5173
```

Open:

```text
http://127.0.0.1:5173
```

Try:

1. Select or create a user.
2. Create/select a chat.
3. Toggle `Context` on or off.
4. Ask:

```text
headache and vomiting
```

5. Ask follow-up:

```text
should I be worried?
```

Expected:

- frontend sends `user_id`, `session_id`, `question`, and `use_context`
- backend logs show session resolution
- answer appears in chat window

## 14. Stop All Local Servers

In each running terminal, press:

```text
Ctrl + C
```

Or stop by ports:

```powershell
Get-NetTCPConnection -LocalPort 8000,8501,5173 -State Listen -ErrorAction SilentlyContinue |
  Select-Object -ExpandProperty OwningProcess |
  Sort-Object -Unique |
  ForEach-Object { Stop-Process -Id $_ -Force }
```

## 15. Local Troubleshooting

### Backend starts but first query is slow

This is normal. The first query loads the RAG system.

### `Module not found "node_modules\vite\bin\vite.js"`

You are probably in the wrong folder. Run:

```powershell
cd D:\HDP_RAG\hdp_rag_v4\demo-frontend-chat-system
bun install
bun.exe node_modules\vite\bin\vite.js --host 127.0.0.1 --port 5173
```

### No documents retrieved

Check:

```powershell
python.exe check_db.py
```

Also confirm:

```env
CHROMA_DIR=chroma_db_dual
```

### User context not used

Make sure the request has:

```json
"use_context": true
```

If using frontend, turn on the `Context` checkbox before sending.

### Follow-up not using previous chat

Make sure the same `session_id` is used for both messages.

### Cloud works but local does not

Compare env values:

Local:

```env
CHROMA_DIR=chroma_db_dual
```

Cloud:

```env
CHROMA_DIR=/app/src/chroma_db_dual
```
