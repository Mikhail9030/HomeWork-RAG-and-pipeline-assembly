"""Прогон RAG-пайплайна на 5 тестовых вопросах с сохранением отчёта в evaluation_results.md."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from config import BASE_DIR, RAGConfig
from rag_pipeline import RAGPipeline, SYSTEM_PROMPT


def format_markdown_report(
    config: RAGConfig,
    num_docs: int,
    num_chunks: int,
    results: list[dict],
    retrieval_only: bool,
) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "# Результаты тестирования RAG-пайплайна",
        "",
        f"**Дата запуска:** {now}  ",
        f"**Режим:** {'только retrieval (--retrieval-only)' if retrieval_only else 'полный RAG (retrieval + LLM)'}",
        "",
        "## Параметры пайплайна",
        "",
        "| Параметр | Значение |",
        "| --- | --- |",
        f"| Количество документов | {num_docs} |",
        f"| Количество чанков | {num_chunks} |",
        f"| chunk_size (символов) | {config.chunk_size} |",
        f"| chunk_overlap (символов) | {config.chunk_overlap} |",
        f"| Embedding-модель | `{config.embedding_model}` |",
        f"| Vector store | ChromaDB (cosine distance), коллекция `{config.collection_name}` |",
        f"| top_k | {config.top_k} |",
        f"| LLM | `{config.llm_model}` (base_url: `{config.llm_base_url or 'default OpenAI'}`) |",
        f"| Temperature | {config.llm_temperature} |",
        "",
        "## System Prompt",
        "",
        "```text",
        SYSTEM_PROMPT.strip(),
        "```",
        "",
        "## Тестовые вопросы и результаты",
        "",
    ]

    for item in results:
        lines.extend(
            [
                f"### Вопрос {item['id']}: {item['type']}",
                "",
                f"**Вопрос:** {item['question']}",
                "",
                f"**Фильтр metadata:** `{json.dumps(item['metadata_filter'], ensure_ascii=False) if item['metadata_filter'] else 'не применялся'}`",
                "",
                f"**Ожидаемые факты (для ручной проверки):** {item['expected_facts']}",
                "",
                "#### Найденные top-k чанки",
                "",
            ]
        )
        for rank, ch in enumerate(item["chunks"], start=1):
            meta = ch["metadata"]
            lines.extend(
                [
                    f"{rank}. **`{ch['chunk_id']}`** — {meta.get('document_name')} / "
                    f"«{meta.get('section')}» (v{meta.get('version')}, similarity=`{ch['similarity']}`, distance=`{ch['distance']}`)",
                    f"   > {ch['text']}",
                    "",
                ]
            )
        lines.extend(
            [
                "#### Ответ LLM",
                "",
                item["answer"],
                "",
                "**Оценка:** _(заполните после проверки: корректно / частично корректно / некорректно)_",
                "",
                "**Комментарий:** _(почему поставлена такая оценка)_",
                "",
                "---",
                "",
            ]
        )

    lines.extend(
        [
            "## Краткий вывод",
            "",
            "- **Использованные параметры:** см. таблицу выше.",
            "- **Какие вопросы отработали хорошо:** _(заполните по итогам запуска)_",
            "- **Где пайплайн ошибся или дал неполный ответ:** _(заполните по итогам запуска)_",
            "- **Что можно улучшить:** попробовать гибридный поиск (BM25 + dense), добавить reranker (например, `BAAI/bge-reranker-v2-m3`), протестировать `chunk_size=300/600` и `top_k=2/4/5`, добавить автоматический порог similarity для вопросов вне базы знаний.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Тестирование RAG-пайплайна на 5 вопросах.")
    parser.add_argument("--top-k", type=int, default=None, help="Переопределить top_k из .env")
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Выполнить только поиск чанков и сборку контекста без вызова LLM.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=BASE_DIR / "evaluation_results.md",
        help="Путь к файлу отчёта (по умолчанию evaluation_results.md).",
    )
    args = parser.parse_args()

    config = RAGConfig()
    pipeline = RAGPipeline(config=config)
    print(f"[1/3] Индексация документов из {config.data_dir} ...")
    chunks = pipeline.build_index()
    print(f"      Загружено документов: {len(pipeline.documents)}, создано чанков: {len(chunks)}")

    questions_path = BASE_DIR / "test_questions.json"
    questions = json.loads(questions_path.read_text(encoding="utf-8"))

    print(f"[2/3] Запуск оценки на {len(questions)} вопросах ...")
    results: list[dict] = []
    for q in questions:
        print(f"\n=== Вопрос {q['id']}: {q['question']} ===")
        resp = pipeline.answer(
            question=q["question"],
            top_k=args.top_k,
            where=q.get("metadata_filter"),
            retrieval_only=args.retrieval_only,
        )
        for idx, ch in enumerate(resp.retrieved_chunks, start=1):
            print(
                f"  [{idx}] {ch.chunk_id} | {ch.metadata.get('document_name')} / "
                f"{ch.metadata.get('section')} | sim={ch.similarity:.4f}"
            )
        print(f"  Ответ: {resp.answer}")
        results.append(
            {
                **q,
                "chunks": [
                    {
                        "chunk_id": ch.chunk_id,
                        "text": ch.text,
                        "metadata": ch.metadata,
                        "distance": ch.distance,
                        "similarity": ch.similarity,
                    }
                    for ch in resp.retrieved_chunks
                ],
                "answer": resp.answer,
            }
        )

    report = format_markdown_report(
        config=config,
        num_docs=len(pipeline.documents),
        num_chunks=len(chunks),
        results=results,
        retrieval_only=args.retrieval_only,
    )
    args.output.write_text(report, encoding="utf-8")
    print(f"\n[3/3] Отчёт сохранён в: {args.output}")


if __name__ == "__main__":
    main()
