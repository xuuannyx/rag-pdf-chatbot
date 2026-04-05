"""FAISS persistence and load/add helpers."""

from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app import config

INDEX_NAME = "company_docs"


def _index_path() -> Path:
    return config.FAISS_DIR / INDEX_NAME


def load_vectorstore(embeddings: Embeddings) -> FAISS | None:
    path = _index_path()
    if not path.exists():
        return None
    return FAISS.load_local(
        str(path),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def save_vectorstore(store: FAISS) -> None:
    path = _index_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    store.save_local(str(path))


def add_documents(embeddings: Embeddings, documents: list[Document]) -> None:
    if not documents:
        return
    existing = load_vectorstore(embeddings)
    if existing is None:
        store = FAISS.from_documents(documents, embeddings)
    else:
        existing.add_documents(documents)
        store = existing
    save_vectorstore(store)
