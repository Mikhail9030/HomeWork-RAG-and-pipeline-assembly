# Базовый RAG-пайплайн по базе знаний «ТехноПоток»

Учебный проект реализует полный базовый RAG-пайплайн (Retrieval-Augmented Generation) для ответов на вопросы по локальной базе из 4 документов вымышленного интернет-магазина электроники «ТехноПоток».

## Структура проекта

```text
rag_pipeline_project/
├── data/
│   ├── 01_delivery_rules.md         # Правила доставки (delivery, v2026-06)
│   ├── 02_returns_and_warranty.md   # Возврат и гарантия (returns_warranty, v2026-05)
│   ├── 03_loyalty_program.md        # Программа лояльности ТехноБонус (loyalty, v2026-07)
│   └── 04_faq_and_support.md        # FAQ и правила поддержки (faq, v2026-08)
├── config.py                        # Параметры пайплайна и чтение .env
├── rag_pipeline.py                  # Загрузка, чанкинг, E5-эмбеддинги, ChromaDB, retrieval, context builder, LLM
├── evaluate.py                      # Прогон 5 тестовых вопросов и сохранение evaluation_results.md
├── main.py                          # Интерактивный CLI (и одиночные запросы)
├── test_questions.json              # Набор из 5 тестовых вопросов
├── report_template.md               # Каркас итогового отчёта для сдачи
├── requirements.txt                 # Зависимости Python
├── .env.example                     # Пример переменных окружения (без секретов)
└── .gitignore                       # Исключает .env и локальный индекс chroma_db/
```

## Зафиксированные параметры пайплайна

| Параметр | Значение |
| --- | --- |
| Python | 3.10+ |
| Количество документов | 4 (`.md` с YAML-подобными метаданными) |
| Способ чанкинга | По разделам Markdown (`##`) + скользящее окно с overlap по границам предложений/слов |
| `chunk_size` | `500` символов (включая заголовок раздела) |
| `chunk_overlap` | `80` символов |
| Количество чанков | **16** (длина от 328 до 478 символов, среднее 404.0) |
| Embedding-модель | `intfloat/multilingual-e5-small` (через `sentence-transformers`, с префиксами `passage:` и `query:`) |
| Vector store | `ChromaDB` (`PersistentClient`, метрика `cosine` / `hnsw:space: cosine`) |
| `top_k` по умолчанию | `3` (передаётся параметром в `retrieve()` и флагом `--top-k`) |
| Поддержка фильтрации | Да, параметр `where` в `retrieve()` (по `document_name`, `category`, `version`, `section`) |
| LLM | Любой OpenAI-совместимый API (`gpt-4o-mini`, локальный Ollama `qwen2.5:7b` / `llama3.1:8b` и др.) |
| `temperature` | `0.0` (минимизация галлюцинаций) |

## Быстрый старт

### 1. Создание виртуального окружения и установка зависимостей

```bash
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Настройка переменных окружения

Скопируйте `.env.example` в `.env`:

```bash
cp .env.example .env
```

Выберите один из вариантов подключения LLM в `.env`:

- **Вариант A — OpenAI API:**
  ```env
  OPENAI_API_KEY=sk-...
  LLM_MODEL=gpt-4o-mini
  ```
- **Вариант B — Локальный Ollama (бесплатно, без внешнего API-ключа):**
  1. Установите [Ollama](https://ollama.com) и скачайте модель: `ollama pull qwen2.5:7b`
  2. В `.env` задайте:
     ```env
     OPENAI_API_KEY=ollama
     OPENAI_BASE_URL=http://localhost:11434/v1
     LLM_MODEL=qwen2.5:7b
     ```
- **Вариант C — Проверка retrieval без LLM-ключа:** просто добавьте флаг `--retrieval-only` (ниже).

> **Важно:** при первом запуске `sentence-transformers` скачает модель `intfloat/multilingual-e5-small` (~470 МБ) в локальный кеш Hugging Face. Никогда не добавляйте файл `.env` и реальные ключи в репозиторий или архив!

### 3. Запуск прогона на 5 тестовых вопросах

Полный RAG-прогон (retrieval + LLM + генерация `evaluation_results.md`):

```bash
python evaluate.py
```

Только retrieval (проверка поиска и сборки контекста без вызова LLM):

```bash
python evaluate.py --retrieval-only
```

С другим значением `top_k`:

```bash
python evaluate.py --top-k 4
```

### 4. Интерактивный режим и одиночный вопрос

```bash
# Интерактивный диалог
python main.py

# Один вопрос
python main.py -q "Сколько стоит экспресс-доставка за 3 часа?" --top-k 3

# Вопрос с фильтром по конкретному документу (metadata)
python main.py -q "В какие часы работает горячая линия?" --doc-filter "FAQ и правила поддержки"
```

## Где смотреть результаты после запуска

После запуска `python evaluate.py` в корне проекта появится файл **`evaluation_results.md`** со всеми 5 вопросами, найденными `top_k` чанками (ID, метаданные, текст, `similarity`), ответами LLM и полями для выставления оценки (`корректно` / `частично корректно` / `некорректно`) и комментария.

## Чек-лист перед сдачей задания

- [ ] Код RAG-пайплайна приложен (`rag_pipeline.py`, `config.py`, `evaluate.py`, `main.py`).
- [ ] База знаний из 4 документов с metadata находится в `data/`.
- [ ] Запущен `python evaluate.py` с реальной LLM (OpenAI / Ollama / аналог) и проверен `evaluation_results.md`.
- [ ] Для каждого из 5 вопросов заполнены поля «Оценка» и «Комментарий», а также раздел «Краткий вывод».
- [ ] В архив / репозиторий **не попали** `.env`, API-ключи, токены и папка `chroma_db/`.
- [ ] В проекте присутствует `.env.example` и этот `README.md`.
