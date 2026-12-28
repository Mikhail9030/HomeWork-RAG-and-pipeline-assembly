"""Централизованная конфигурация параметров RAG-пайплайна."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class RAGConfig:
    # Пути
    data_dir: Path = BASE_DIR / "data"
    chroma_dir: Path = BASE_DIR / os.getenv("CHROMA_PERSIST_DIR", "chroma_db")
    collection_name: str = os.getenv("CHROMA_COLLECTION", "technopotok_kb")

    # Параметры chunking (зафиксированы для воспроизводимости)
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "500"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "80"))

    # Модель эмбеддингов (работает локально на CPU/GPU, поддерживает русский язык)
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "intfloat/multilingual-e5-small"
    )

    # Параметр retrieval по умолчанию
    top_k: int = int(os.getenv("TOP_K", "3"))

    # Настройки LLM (OpenAI-совместимый API: OpenAI, Ollama, OpenRouter, VseGPT и др.)
    llm_api_key: str = os.getenv("OPENAI_API_KEY", "")
    llm_base_url: str | None = os.getenv("OPENAI_BASE_URL") or None
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.0"))
    llm_max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "500"))
