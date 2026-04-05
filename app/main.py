"""FastAPI RAG API: upload PDFs, index into FAISS, ask questions."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app import config
from app.rag import ingest, qa


@asynccontextmanager
async def lifespan(app: FastAPI):
    config.ensure_data_dirs()
    yield


app = FastAPI(
    title="RAG PDF Chatbot",
    description="Upload PDFs → embeddings → FAISS → question answering",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskBody(BaseModel):
    question: str = Field(..., min_length=1, description="User question about uploaded documents")


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    chunks_used: int


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a .pdf file.")
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file.")
    try:
        path, chunks = ingest.save_upload_and_ingest(raw, file.filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingest failed: {e!s}") from e
    return {
        "filename": file.filename,
        "stored_path": path,
        "chunks_indexed": chunks,
    }


@app.post("/ask", response_model=AskResponse)
def ask(body: AskBody):
    try:
        out = qa.answer_question(body.question.strip())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"QA failed: {e!s}") from e
    return AskResponse(**out)
