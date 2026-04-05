# RAG PDF Chatbot

FastAPI service that ingests PDFs into a **FAISS** vector index and answers questions with **OpenAI** (retrieval-augmented generation). Upload PDFs via the API, then ask questions grounded in the indexed text.

## Stack

- **FastAPI** + **Uvicorn** — HTTP API
- **LangChain** — document loading, splitting, OpenAI chat/embeddings
- **PyPDF** — PDF text extraction
- **FAISS** — vector similarity search (persisted on disk)

## API

| Method | Path      | Description                       |
| ------ | --------- | --------------------------------- |
| `GET`  | `/health` | Liveness check                    |
| `POST` | `/upload` | Multipart upload of a `.pdf` file |
| `POST` | `/ask`    | JSON body `{ "question": "..." }` |
| `GET`  | `/docs`   | Swagger UI                        |
| `GET`  | `/redoc`  | ReDoc                             |

## Prerequisites

- Python **3.10+** (3.11 recommended)
- An [OpenAI API key](https://platform.openai.com/account/api-keys) — required for the **chat** model; also for **embeddings** unless you enable Hugging Face embeddings (see below)

## Setup

From the repository root (the folder that contains the `app` package):

```bash
python -m venv .venv
```

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Do **not** run `python -m venv .venv` while that same `.venv` is already activated (Windows may report permission denied on `python.exe`).

**macOS / Linux**

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## Environment

Create a `.env` file in the project root (loaded by `app/config.py`):

```env
OPENAI_API_KEY=sk-...

# Optional
# OPENAI_CHAT_MODEL=gpt-4o-mini
# OPENAI_EMBEDDING_MODEL=text-embedding-3-small

# RAG tuning
# RAG_CHUNK_SIZE=1000
# RAG_CHUNK_OVERLAP=200
# RAG_RETRIEVAL_K=4

# Local embeddings (install requirements-hf.txt first)
# USE_HF_EMBEDDINGS=false
# HF_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

## Run

From the directory that **directly** contains `app/`:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

- API base: http://127.0.0.1:8000
- Swagger UI: http://127.0.0.1:8000/docs

## Usage

1. **Upload** a PDF (`POST /upload`, form field `file`). The server saves it under `data/pdfs/`, chunks and embeds the text, and merges vectors into `data/faiss_index/`.
2. **Ask** (`POST /ask`, JSON `{"question": "..."}`). The service retrieves the top `RAG_RETRIEVAL_K` similar chunks and answers using only that context.

Example `ask` body:

```json
{
  "question": "What are the main requirements in the document?"
}
```

Response fields: `answer`, `sources` (chunk metadata paths/names), `chunks_used`.

Prefer **specific** questions aligned with the PDF; very vague prompts may retrieve weak snippets because only a small number of chunks is sent to the model.

## Data on disk

| Path                             | Purpose                                     |
| -------------------------------- | ------------------------------------------- |
| `data/pdfs/`                     | Stored uploads (unique filename per upload) |
| `data/faiss_index/company_docs/` | Saved FAISS index                           |

Restarting the server **does not** remove this data. To reset: stop the app, delete `data/faiss_index` (and optionally `data/pdfs`), then start again and re-upload.

## Optional: Hugging Face embeddings

```bash
pip install -r requirements-hf.txt
```

Set `USE_HF_EMBEDDINGS=true` in `.env`. The **chat** step still uses OpenAI and needs `OPENAI_API_KEY`.

## Optional: encrypted PDFs

If ingest fails with **`cryptography>=3.1` / AES**, install:

```bash
pip install "cryptography>=3.1"
```

Password-protected PDFs may need extra handling beyond the default loader.

## Project layout

```
app/
  main.py              # Routes: /health, /upload, /ask
  config.py            # Paths, env, RAG defaults
  rag/
    ingest.py          # PDF → chunks → embed → index
    vectorstore.py     # FAISS load / save / add
    embeddings_factory.py
    qa.py              # Retrieve → OpenAI chat → response
```

## Troubleshooting

| Symptom                      | What to check                                                                      |
| ---------------------------- | ---------------------------------------------------------------------------------- |
| `401` / invalid API key      | `OPENAI_API_KEY` in `.env`; restart Uvicorn after changes                          |
| `No vector index found`      | Upload at least one PDF successfully first                                         |
| Permission denied on `.venv` | Deactivate venv before recreating `python -m venv .venv`, or use a new folder name |
