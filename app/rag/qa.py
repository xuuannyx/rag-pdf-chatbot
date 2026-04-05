"""Retrieve chunks and answer with an LLM."""

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from app import config
from app.rag.embeddings_factory import get_embeddings
from app.rag.vectorstore import load_vectorstore


SYSTEM_PROMPT = """You are a helpful assistant that answers questions using only the provided context.
If the answer is not in the context, say you don't know based on the documents.
Cite the document source when it helps (use the source metadata)."""


def answer_question(question: str) -> dict:
    embeddings = get_embeddings()
    store = load_vectorstore(embeddings)
    if store is None:
        raise ValueError(
            "No vector index found. Upload at least one PDF first (POST /upload)."
        )

    retriever = store.as_retriever(search_kwargs={"k": config.RETRIEVAL_K})
    docs = retriever.invoke(question)
    context = "\n\n".join(
        f"[Source: {d.metadata.get('source', 'unknown')}]\n{d.page_content}" for d in docs
    )

    if not config.OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY is required for the chat model. "
            "(Embeddings can use Hugging Face via USE_HF_EMBEDDINGS=true.)"
        )

    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(model=config.OPENAI_CHAT_MODEL, api_key=config.OPENAI_API_KEY)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            (
                "human",
                "Context:\n{context}\n\nQuestion: {question}",
            ),
        ]
    )

    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})
    sources = list({d.metadata.get("source", "unknown") for d in docs})
    return {
        "answer": answer,
        "sources": sources,
        "chunks_used": len(docs),
    }
