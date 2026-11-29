import os

from langchain_ollama import ChatOllama, OllamaEmbeddings

_DEFAULT_CHAT = "gemma3:4b"
_DEFAULT_EMBED = "nomic-embed-text"


def get_chat_model() -> ChatOllama:
    """LLM для общего использования (текст, без JSON)"""
    model_name = os.getenv("OLLAMA_CHAT_MODEL", _DEFAULT_CHAT)
    return ChatOllama(
        model=model_name,
        temperature=0.2,
        num_predict=8192,

        num_ctx=16384,
        top_p=0.9,
        repeat_penalty=1.1
    )


def get_structured_model() -> ChatOllama:
    """LLM с принудительным JSON-выводом (Ollama native format=json)"""
    model_name = os.getenv("OLLAMA_CHAT_MODEL", _DEFAULT_CHAT)
    return ChatOllama(
        model=model_name,
        temperature=0.0,
        num_predict=4096,
        num_ctx=8192,
        format="json",
    )


def get_embedding_model() -> OllamaEmbeddings:
    """Отдельная embedding-модель"""
    embed_name = os.getenv("OLLAMA_EMBED_MODEL", _DEFAULT_EMBED)
    return OllamaEmbeddings(model=embed_name)
