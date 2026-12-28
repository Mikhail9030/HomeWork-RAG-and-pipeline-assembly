"""Точка входа CLI для работы с базовым RAG-пайплайном."""

from __future__ import annotations

import argparse

from config import RAGConfig
from rag_pipeline import RAGPipeline


def print_response(resp) -> None:
    print("\n--- Найденные чанки (top-k) ---")
    for idx, ch in enumerate(resp.retrieved_chunks, start=1):
        meta = ch.metadata
        print(
            f"[{idx}] {ch.chunk_id} | Источник: {meta.get('document_name')} | "
            f"Раздел: {meta.get('section')} | Версия: {meta.get('version')} | "
            f"similarity={ch.similarity:.4f}"
        )
        print(f"    {ch.text}")

    print("\n--- Сформированный контекст ---")
    print(resp.context)

    print("\n--- Ответ LLM ---")
    print(resp.answer)
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Базовый RAG-пайплайн по базе знаний ТехноПоток.")
    parser.add_argument("-q", "--question", type=str, default=None, help="Задать один вопрос и выйти.")
    parser.add_argument("--top-k", type=int, default=None, help="Количество чанков для retrieval.")
    parser.add_argument(
        "--doc-filter",
        type=str,
        default=None,
        help="Необязательный фильтр по metadata document_name (например, 'Правила доставки').",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Только поиск и сборка контекста без обращения к LLM.",
    )
    args = parser.parse_args()

    config = RAGConfig()
    pipeline = RAGPipeline(config=config)
    chunks = pipeline.build_index()
    print(
        f"Индекс готов: {len(pipeline.documents)} документов, {len(chunks)} чанков "
        f"(chunk_size={config.chunk_size}, overlap={config.chunk_overlap}, top_k={args.top_k or config.top_k})."
    )

    where = {"document_name": args.doc_filter} if args.doc_filter else None

    if args.question:
        resp = pipeline.answer(
            question=args.question,
            top_k=args.top_k,
            where=where,
            retrieval_only=args.retrieval_only,
        )
        print_response(resp)
        return

    print("Введите вопрос (или 'exit' для выхода):")
    while True:
        try:
            question = input("\nВопрос > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nВыход.")
            break
        if not question or question.lower() in {"exit", "quit", "выход"}:
            print("Выход.")
            break
        resp = pipeline.answer(
            question=question,
            top_k=args.top_k,
            where=where,
            retrieval_only=args.retrieval_only,
        )
        print_response(resp)


if __name__ == "__main__":
    main()
