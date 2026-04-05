"""PDF text extraction and chunking."""

import uuid
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from app import config
from app.rag import vectorstore
from app.rag.embeddings_factory import get_embeddings


def pdf_to_documents(pdf_path: Path, source_name: str | None = None) -> list[Document]:
    loader = PyPDFLoader(str(pdf_path))
    pages = loader.load()
    label = source_name or pdf_path.name
    for doc in pages:
        doc.metadata.setdefault("source", label)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    return splitter.split_documents(pages)


def ingest_pdf_file(pdf_path: Path, original_filename: str) -> int:
    """Chunk and embed one PDF; return number of chunks stored."""
    docs = pdf_to_documents(pdf_path, source_name=original_filename)
    embeddings = get_embeddings()
    vectorstore.add_documents(embeddings, docs)
    return len(docs)


def save_upload_and_ingest(file_bytes: bytes, original_filename: str) -> tuple[str, int]:
    config.ensure_data_dirs()
    safe_stem = Path(original_filename).stem or "document"
    unique = f"{safe_stem}_{uuid.uuid4().hex[:8]}.pdf"
    dest = config.PDF_DIR / unique
    dest.write_bytes(file_bytes)
    n = ingest_pdf_file(dest, original_filename)
    return str(dest), n
