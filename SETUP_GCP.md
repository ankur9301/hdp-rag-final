# Google Cloud Run Setup

This guide deploys the FastAPI RAG backend to Google Cloud Run using the current working setup:

```text
Cloud Run container
  -> FastAPI
  -> Chroma DB copied into the Docker image
  -> Gemini through Vertex AI ADC
```

No Gemini API key is needed for this path.

## Prerequisites

- Google Cloud project with billing enabled
- Vertex AI / Gemini access working through ADC
- `chroma_db_dual/` present in the project root
- Local backend already tested with [LOCAL_CHECK.md](./LOCAL_CHECK.md)

Local Chroma check:

```powershell
cd D:\HDP_RAG\hdp_rag_v4
.\venv\Scripts\Activate
python.exe check_db.py
```

Expected:

```text
COUNT: 9103
```

Your count may differ if you rebuilt the vector DB. The Cloud Run count should match the local count.

## 1. Select Project

PowerShell:

```powershell
gcloud config set project hdp-rag-5
gcloud config get-value project
```

Expected:

```text
hdp-rag-5
```

## 2. Enable Required APIs

```powershell
gcloud services enable `
  run.googleapis.com `
  cloudbuild.googleapis.com `
  artifactregistry.googleapis.com `
  aiplatform.googleapis.com
```

## 3. Grant Runtime Service Account Permissions

For project `hdp-rag-5`, your project number is:

```text
614191134288
```

The default Cloud Run runtime service account is:

```text
614191134288-compute@developer.gserviceaccount.com
```

Grant Vertex AI access:

```powershell
gcloud projects add-iam-policy-binding hdp-rag-5 `
  --member="serviceAccount:614191134288-compute@developer.gserviceaccount.com" `
  --role="roles/aiplatform.user"
```

Optional build/storage permissions if Cloud Build complains:

```powershell
gcloud projects add-iam-policy-binding hdp-rag-5 `
  --member="serviceAccount:614191134288-compute@developer.gserviceaccount.com" `
  --role="roles/storage.objectViewer"

gcloud projects add-iam-policy-binding hdp-rag-5 `
  --member="serviceAccount:614191134288-compute@developer.gserviceaccount.com" `
  --role="roles/artifactregistry.writer"

gcloud projects add-iam-policy-binding hdp-rag-5 `
  --member="serviceAccount:614191134288-compute@developer.gserviceaccount.com" `
  --role="roles/cloudbuild.builds.builder"
```

## 4. Confirm Chroma Is Included In Deploy Source

Cloud Run does not read Chroma from a separate bucket in this setup.

The Dockerfile copies the DB into the image:

```dockerfile
COPY chroma_db_dual/ ./src/chroma_db_dual/
```

Make sure:

```powershell
Test-Path chroma_db_dual
Get-ChildItem chroma_db_dual
```

Also make sure `.gcloudignore` does not ignore `chroma_db_dual/`.

## 5. Deploy

Important PowerShell rule:

The full `--set-env-vars` value must be wrapped in quotes. If it is not quoted, PowerShell/gcloud can glue all env vars into `CHROMA_DIR`, causing Cloud Run to open an empty Chroma DB.

Use this exact working command:

```powershell
gcloud run deploy hdp-medical-rag `
  --source . `
  --region us-central1 `
  --allow-unauthenticated `
  --memory 4Gi `
  --cpu 2 `
  --timeout 900 `
  --concurrency 1 `
  --set-env-vars "CHROMA_DIR=/app/src/chroma_db_dual,GEMINI_AUTH_MODE=vertex_adc,GEMINI_VERTEX_PROJECT=hdp-rag-5,GEMINI_VERTEX_LOCATION=us-central1,GEMINI_MODEL=gemini-2.5-flash,USE_CACHE=true,USE_MOCK_USERS=true,DEMO_STORAGE_MODE=local"
```

Expected result:

```text
Service [hdp-medical-rag] ... has been deployed
Service URL: https://hdp-medical-rag-614191134288.us-central1.run.app
```

## 6. Verify Health

```powershell
Invoke-RestMethod `
  -Uri "https://hdp-medical-rag-614191134288.us-central1.run.app/" `
  -Method GET
```

Expected:

```text
status
------
healthy
```

## 7. Verify Chroma DB In Cloud Run

```powershell
Invoke-RestMethod `
  -Uri "https://hdp-medical-rag-614191134288.us-central1.run.app/debug/vector-db" `
  -Method GET
```

Expected:

```text
CHROMA_DIR       : /app/src/chroma_db_dual
exists           : True
is_dir           : True
files            : includes chroma.sqlite3 and index files
collection_count : 9103
error            :
```

If `collection_count` is blank but `/ask` works, the debug endpoint could not load the embedding model during the diagnostic call. The real test is `/ask`.

Bad output example:

```text
CHROMA_DIR : /app/src/chroma_db_dual GEMINI_AUTH_MODE=vertex_adc ...
collection_count : 0
```

That means `--set-env-vars` was not quoted. Redeploy with the quoted command in Step 5.

## 8. Verify RAG

Basic question:

```powershell
Invoke-RestMethod `
  -Uri "https://hdp-medical-rag-614191134288.us-central1.run.app/ask" `
  -Method POST `
  -ContentType "application/json" `
  -Body '{"question":"What is preeclampsia?","use_context":false}'
```

Expected:

- `answer` is not empty
- `sources` contains URLs
- `latency_retrieval` is not always `0`
- Cloud logs show `Raw docs retrieved` greater than `0`

Symptom question:

```powershell
Invoke-RestMethod `
  -Uri "https://hdp-medical-rag-614191134288.us-central1.run.app/ask" `
  -Method POST `
  -ContentType "application/json" `
  -Body '{"question":"headache and vomiting","use_context":false}'
```

Expected answer should mention possible preeclampsia warning signs and cite sources such as ACOG or Preeclampsia Foundation.

## 9. Verify Context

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
  session_id = "cloud-context-test-1"
} | ConvertTo-Json -Depth 5

Invoke-RestMethod `
  -Uri "https://hdp-medical-rag-614191134288.us-central1.run.app/ask" `
  -Method POST `
  -ContentType "application/json" `
  -Body $body
```

Expected logs:

```text
Used user context? : True
```

## 10. Verify Follow-Up Session

First question:

```powershell
Invoke-RestMethod `
  -Uri "https://hdp-medical-rag-614191134288.us-central1.run.app/ask" `
  -Method POST `
  -ContentType "application/json" `
  -Body '{"question":"headache and vomiting","use_context":false,"session_id":"cloud-followup-test-1"}'
```

Follow-up:

```powershell
Invoke-RestMethod `
  -Uri "https://hdp-medical-rag-614191134288.us-central1.run.app/ask" `
  -Method POST `
  -ContentType "application/json" `
  -Body '{"question":"should I be worried?","use_context":false,"session_id":"cloud-followup-test-1"}'
```

Expected:

The second answer should relate to the previous headache/vomiting topic.

## 11. Read Logs

Recent logs:

```powershell
gcloud run services logs read hdp-medical-rag `
  --region us-central1 `
  --limit 100
```

Live logs:

```powershell
gcloud run services logs tail hdp-medical-rag `
  --region us-central1
```

If asked to install the log-streaming component, choose `y`.

Useful log lines:

```text
Vector DB path: /app/src/chroma_db_dual
Vector DB exists: True
Vector DB collection count: 9103
Raw docs retrieved: <number greater than 0>
RAG Loaded
```

## 12. Point Local React Frontend To Cloud Run

```powershell
cd D:\HDP_RAG\hdp_rag_v4\demo-frontend-chat-system
$env:VITE_API_BASE_URL="https://hdp-medical-rag-614191134288.us-central1.run.app"
bun.exe node_modules\vite\bin\vite.js --host 127.0.0.1 --port 5173
```

Open:

```text
http://127.0.0.1:5173
```

## Common Problems

### All queries return fallback / no docs

Check:

```powershell
Invoke-RestMethod `
  -Uri "https://hdp-medical-rag-614191134288.us-central1.run.app/debug/vector-db" `
  -Method GET
```

If `CHROMA_DIR` contains multiple env vars glued together, redeploy with quoted `--set-env-vars`.

If `files` is empty, `chroma_db_dual/` was not included in the deploy source.

If `collection_count` is `0`, Cloud Run is reading an empty Chroma collection.

### Vertex permission error

Grant:

```powershell
gcloud projects add-iam-policy-binding hdp-rag-5 `
  --member="serviceAccount:614191134288-compute@developer.gserviceaccount.com" `
  --role="roles/aiplatform.user"
```

### First request is slow

Expected. The first request loads Chroma, embeddings, and Gemini client setup.

## Teaching Checklist

1. Show `chroma_db_dual/` locally and explain it is copied into the Docker image.
2. Show `Dockerfile`, especially `COPY chroma_db_dual/ ./src/chroma_db_dual/`.
3. Deploy with the quoted `--set-env-vars` command.
4. Check `/debug/vector-db`.
5. Ask `What is preeclampsia?`.
6. Open logs and point out `Raw docs retrieved`.
