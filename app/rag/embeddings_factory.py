"""Create embedding model (OpenAI or Hugging Face)."""

from langchain_core.embeddings import Embeddings

from app import config


def get_embeddings() -> Embeddings:
    if config.USE_HF_EMBEDDINGS:
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError as e:
            raise ImportError(
                "Hugging Face embeddings require extra packages. Run: "
                "pip install -r requirements-hf.txt"
            ) from e

        return HuggingFaceEmbeddings(model_name=config.HF_EMBEDDING_MODEL)

    if not config.OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY is required when USE_HF_EMBEDDINGS is false. "
            "Set it in .env or enable Hugging Face embeddings."
        )

    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=config.OPENAI_EMBEDDING_MODEL,
        api_key=config.OPENAI_API_KEY,
    )
