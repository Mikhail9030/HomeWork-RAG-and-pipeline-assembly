"""Базовый RAG-пайплайн: загрузка -> чанкинг -> эмбеддинги -> ChromaDB -> retrieval -> context -> LLM."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config import RAGConfig

SYSTEM_PROMPT = """Ты — внимательный ассистент службы поддержки интернет-магазина «ТехноПоток».
Отвечай на вопрос пользователя СТРОГО на основе переданного ниже контекста.

Обязательные правила:
1. Используй только факты, которые явно присутствуют в переданных фрагментах контекста.
2. Не додумывай числа, условия, сроки, тарифы и исключения, если их нет в контексте.
3. Если в контексте недостаточно информации для точного ответа, честно скажи:
   «В предоставленных документах недостаточно информации для ответа на этот вопрос.»
4. Отвечай кратко, точно и понятно на русском языке. При необходимости указывай источник (название документа и раздел).
"""

USER_PROMPT_TEMPLATE = """Контекст из базы знаний:
{context}

Вопрос пользователя:
{question}

Дай точный и краткий ответ строго по контексту выше:"""


@dataclass
class Document:
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    chunk_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    distance: float
    similarity: float


@dataclass
class RAGResponse:
    question: str
    answer: str
    retrieved_chunks: list[RetrievedChunk]
    context: str
    system_prompt: str
    user_prompt: str


def parse_frontmatter(raw_text: str) -> tuple[dict[str, str], str]:
    """Разбирает простой YAML-подобный заголовок --- key: value --- в начале файла."""
    if not raw_text.startswith("---"):
        return {}, raw_text.strip()

    match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", raw_text, flags=re.DOTALL)
    if not match:
        return {}, raw_text.strip()

    meta_block, body = match.group(1), match.group(2)
    metadata: dict[str, str] = {}
    for line in meta_block.splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        metadata[key.strip()] = value.strip().strip('"').strip("'")
    return metadata, body.strip()


def load_documents(data_dir: Path) -> list[Document]:
    """Загружает .md и .txt документы из директории вместе с metadata."""
    documents: list[Document] = []
    files = sorted(
        p for p in Path(data_dir).iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt"}
    )
    if not files:
        raise FileNotFoundError(f"В директории {data_dir} не найдены файлы .md или .txt")

    for file_path in files:
        raw_text = file_path.read_text(encoding="utf-8")
        frontmatter, body = parse_frontmatter(raw_text)
        metadata = {
            "document_name": frontmatter.get("document_name", file_path.stem),
            "category": frontmatter.get("category", "general"),
            "version": frontmatter.get("version", "unknown"),
            "source_file": file_path.name,
        }
        documents.append(Document(text=body, metadata=metadata))
    return documents


def split_by_markdown_sections(text: str) -> list[tuple[str, str]]:
    """Делит текст документа по заголовкам второго уровня (## ...)."""
    lines = text.splitlines()
    sections: list[tuple[str, str]] = []
    current_title = "Общая информация"
    current_lines: list[str] = []

    for line in lines:
        if line.startswith("## "):
            if current_lines:
                content = "\n".join(current_lines).strip()
                if content:
                    sections.append((current_title, content))
            current_title = line[3:].strip()
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines:
        content = "\n".join(current_lines).strip()
        if content:
            sections.append((current_title, content))

    return sections


def split_text_with_overlap(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Делит длинный фрагмент по символам с overlap, стараясь не рвать слова и предложения."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap должен быть меньше chunk_size")

    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= chunk_size:
        return [text] if text else []

    chunks: list[str] = []
    start = 0
    length = len(text)

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            # Стараемся завершиться на конце предложения или на пробеле
            window = text[start:end]
            split_pos = max(window.rfind(". "), window.rfind("! "), window.rfind("? "))
            if split_pos != -1 and split_pos >= int(chunk_size * 0.55):
                end = start + split_pos + 1
            else:
                space_pos = window.rfind(" ")
                if space_pos != -1 and space_pos >= int(chunk_size * 0.55):
                    end = start + space_pos

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= length:
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[Chunk]:
    """Разбивает документы на чанки с сохранением metadata и заголовка раздела."""
    chunks: list[Chunk] = []
    for doc_idx, doc in enumerate(documents, start=1):
        sections = split_by_markdown_sections(doc.text)
        doc_chunk_num = 0
        for section_title, section_body in sections:
            # Резервируем место под заголовок раздела, чтобы итоговый чанк не превышал chunk_size
            prefix = f"{section_title}. "
            effective_size = max(chunk_size - len(prefix), chunk_overlap + 50)
            pieces = split_text_with_overlap(
                section_body, chunk_size=effective_size, chunk_overlap=chunk_overlap
            )
            for part_idx, piece in enumerate(pieces, start=1):
                doc_chunk_num += 1
                chunk_id = f"doc{doc_idx:02d}_chunk{doc_chunk_num:02d}"
                # Добавляем название раздела прямо в текст чанка, чтобы сохранить смысл при split
                chunk_text = f"{section_title}. {piece}"
                metadata = {
                    **doc.metadata,
                    "section": section_title,
                    "chunk_id": chunk_id,
                    "part_in_section": part_idx,
                    "parts_in_section": len(pieces),
                    "char_length": len(chunk_text),
                }
                chunks.append(Chunk(chunk_id=chunk_id, text=chunk_text, metadata=metadata))
    return chunks


class EmbeddingModel:
    """Обёртка над sentence-transformers с поддержкой префиксов моделей семейства E5."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small") -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.use_e5_prefix = "e5" in model_name.lower()
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prepared = [f"passage: {t}" for t in texts] if self.use_e5_prefix else texts
        vectors = self.model.encode(prepared, normalize_embeddings=True, show_progress_bar=False)
        return vectors.tolist()

    def embed_query(self, query: str) -> list[float]:
        prepared = f"query: {query}" if self.use_e5_prefix else query
        vector = self.model.encode([prepared], normalize_embeddings=True, show_progress_bar=False)
        return vector[0].tolist()


class ChromaVectorStore:
    """Локальное векторное хранилище на базе ChromaDB (косинусное расстояние)."""

    def __init__(self, persist_dir: Path, collection_name: str) -> None:
        import chromadb

        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def reset_and_index(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Пересоздаёт коллекцию и записывает в неё чанки, векторы и метаданные."""
        try:
            self.client.delete_collection(name=self.collection_name)
        except Exception:
            pass

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self.collection.add(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            metadatas=[chunk.metadata for chunk in chunks],
            embeddings=embeddings,
        )

    def count(self) -> int:
        return int(self.collection.count())

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 3,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        total = self.count()
        if total == 0:
            return []

        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": min(top_k, total),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        raw = self.collection.query(**kwargs)
        ids = raw["ids"][0]
        docs = raw["documents"][0]
        metas = raw["metadatas"][0]
        dists = raw["distances"][0]

        results: list[RetrievedChunk] = []
        for chunk_id, text, meta, dist in zip(ids, docs, metas, dists):
            distance = float(dist)
            results.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    text=text,
                    metadata=dict(meta),
                    distance=round(distance, 4),
                    similarity=round(1.0 - distance, 4),
                )
            )
        return results


def build_context(retrieved_chunks: list[RetrievedChunk]) -> str:
    """Объединяет найденные чанки в структурированный контекст с явными разделителями."""
    if not retrieved_chunks:
        return "Релевантные фрагменты не найдены."

    blocks: list[str] = []
    for idx, chunk in enumerate(retrieved_chunks, start=1):
        meta = chunk.metadata
        header = (
            f"[Фрагмент {idx}]\n"
            f"Источник: {meta.get('document_name', 'Неизвестно')} | "
            f"Раздел: {meta.get('section', 'Общая информация')} | "
            f"Версия: {meta.get('version', 'unknown')} | "
            f"ID: {chunk.chunk_id} | Similarity: {chunk.similarity:.4f}"
        )
        blocks.append(f"{header}\nТекст: {chunk.text}")
    return "\n\n".join(blocks)


def call_llm(
    config: RAGConfig,
    system_prompt: str,
    user_prompt: str,
) -> str:
    """Вызывает LLM через OpenAI-совместимый API (OpenAI, Ollama, OpenRouter и др.)."""
    if not config.llm_api_key:
        raise ValueError(
            "Не задан OPENAI_API_KEY. Скопируйте .env.example в .env и укажите ключ "
            "(для локального Ollama можно указать OPENAI_API_KEY=ollama и "
            "OPENAI_BASE_URL=http://localhost:11434/v1). "
            "Либо запустите скрипт с флагом --retrieval-only."
        )

    from openai import OpenAI

    client_kwargs: dict[str, Any] = {"api_key": config.llm_api_key}
    if config.llm_base_url:
        client_kwargs["base_url"] = config.llm_base_url

    client = OpenAI(**client_kwargs)
    completion = client.chat.completions.create(
        model=config.llm_model,
        temperature=config.llm_temperature,
        max_tokens=config.llm_max_tokens,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return (completion.choices[0].message.content or "").strip()


class RAGPipeline:
    """Полный базовый RAG-пайплайн."""

    def __init__(self, config: RAGConfig | None = None) -> None:
        self.config = config or RAGConfig()
        self.embedder: EmbeddingModel | None = None
        self.vector_store: ChromaVectorStore | None = None
        self.documents: list[Document] = []
        self.chunks: list[Chunk] = []

    def _ensure_backends(self) -> None:
        if self.embedder is None:
            self.embedder = EmbeddingModel(self.config.embedding_model)
        if self.vector_store is None:
            self.vector_store = ChromaVectorStore(
                persist_dir=self.config.chroma_dir,
                collection_name=self.config.collection_name,
            )

    def build_index(self) -> list[Chunk]:
        """Загружает документы, делит на чанки, считает эмбеддинги и сохраняет в ChromaDB."""
        self.documents = load_documents(self.config.data_dir)
        self.chunks = chunk_documents(
            self.documents,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        self._ensure_backends()
        assert self.embedder is not None and self.vector_store is not None
        embeddings = self.embedder.embed_documents([c.text for c in self.chunks])
        self.vector_store.reset_and_index(self.chunks, embeddings)
        return self.chunks

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Возвращает top-k наиболее релевантных чанков с их метаданными."""
        self._ensure_backends()
        assert self.embedder is not None and self.vector_store is not None
        k = top_k if top_k is not None else self.config.top_k
        query_embedding = self.embedder.embed_query(question)
        return self.vector_store.search(query_embedding=query_embedding, top_k=k, where=where)

    def answer(
        self,
        question: str,
        top_k: int | None = None,
        where: dict[str, Any] | None = None,
        retrieval_only: bool = False,
    ) -> RAGResponse:
        """Выполняет полный цикл: retrieval -> context builder -> prompt -> LLM."""
        retrieved = self.retrieve(question=question, top_k=top_k, where=where)
        context = build_context(retrieved)
        user_prompt = USER_PROMPT_TEMPLATE.format(context=context, question=question)

        if retrieval_only:
            llm_answer = (
                "[Режим --retrieval-only: вызов LLM отключён. "
                "Проверьте найденные фрагменты и контекст выше.]"
            )
        else:
            llm_answer = call_llm(
                config=self.config,
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
            )

        return RAGResponse(
            question=question,
            answer=llm_answer,
            retrieved_chunks=retrieved,
            context=context,
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )
