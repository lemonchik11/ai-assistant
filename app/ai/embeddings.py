from enum import StrEnum

# from google import genai
# from google.genai import types
from functools import cache

from langchain.embeddings import init_embeddings

from app.config import settings


class EmbeddingTaskType(StrEnum):
    RETRIEVAL_DOCUMENT = 'RETRIEVAL_DOCUMENT'
    RETRIEVAL_QUERY = 'RETRIEVAL_QUERY'



@cache
def get_embeddings():
    return init_embeddings(
        settings.EMBEDDING_MODEL,
        provider=settings.CHAT_MODEL_PROVIDER,
        api_key=settings.CHAT_MODEL_API_KEY,
        dimensions=settings.DIMENSIONS,
        base_url=settings.CHAT_MODEL_BASE_URL
    )


def embed(texts: list[str], task_type: EmbeddingTaskType) -> list[list[float]]:
    embeddings = get_embeddings()

    return embeddings.embed_documents(texts)