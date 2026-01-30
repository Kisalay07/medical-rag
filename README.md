# Medical RAG Chatbot (Pinecone + Groq) — Render Ready

A minimal **medical chatbot RAG** app that:
- builds embeddings from `Medical_book.pdf` using **Pinecone Inference**
- stores/searches vectors in **Pinecone**
- generates grounded answers using **Groq Chat Completions**
- runs a simple web UI (`/`) and is deployable to **Render**

> ⚠️ Safety: This app provides **general information** from the book; it does **not** diagnose or prescribe.

---

## 1) Setup (local)

### Install
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Environment variables
Create a `.env` file (or set these in your shell):

```bash
# Required
PINECONE_API_KEY=...
PINECONE_INDEX_NAME=medical-book-index
GROQ_API_KEY=...

# Optional (defaults shown)
PINECONE_NAMESPACE=medical-book
PINECONE_EMBED_MODEL=multilingual-e5-large
PINECONE_DIMENSION=1024
PINECONE_METRIC=cosine
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1

GROQ_MODEL=llama-3.1-70b-versatile
TOP_K=5
MAX_TOKENS=800
```

---

## 2) Ingest the PDF into Pinecone

Put your book at: `data/Medical_book.pdf`

Then run:
```bash
python ingest.py --pdf data/Medical_book.pdf
```

This will:
- create the Pinecone index if it doesn't exist
- chunk the PDF (default: chunk_size=500, overlap=20)
- embed chunks via Pinecone Inference
- upsert vectors into Pinecone (with page numbers in metadata)

---

## 3) Run the app locally

```bash
python app.py
```

Open: http://localhost:8080

---

## 4) Deploy to Render

### Recommended approach
1. Push this project to GitHub.
2. In Render: **New > Web Service** (from your repo)
3. Settings:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:app`
4. Add the same environment variables in Render (**Environment** tab).
5. Deploy.

### Important note about ingestion
Render deploys should be **fast**. For large PDFs, ingest **locally** (Step 2) so the vectors are already in Pinecone.
After ingestion, your Render app only needs to **query** Pinecone.

---

## Routes

- `GET /` → chat UI
- `POST /get` → returns chatbot answer (used by the HTML page)
- `GET /health` → health check

---
