# Базовый RAG-пайплайн по базе знаний «ТехноПоток»

Учебный проект реализует полный базовый RAG-пайплайн (Retrieval-Augmented Generation) для ответов на вопросы по локальной базе из 4 документов вымышленного интернет-магазина электроники «ТехноПоток».

## Структура проекта

```text
ДЗ Сборка RAG Пайплайна/
├── .venv/                           # Виртуальное окружение Python (локально, в .gitignore)
├── chroma_db/                       # Локальный индекс ChromaDB (создаётся при запуске, в .gitignore)
├── data/
│   ├── 01_delivery_rules.md         # Правила доставки (delivery, v2026-06)
│   ├── 02_returns_and_warranty.md   # Возврат и гарантия (returns_warranty, v2026-05)
│   ├── 03_loyalty_program.md        # Программа лояльности ТехноБонус (loyalty, v2026-07)
│   └── 04_faq_and_support.md        # FAQ и правила поддержки (faq, v2026-08)
├── .env                             # Локальные ключи API (создаётся из .env.example, в .gitignore)
├── .env.example                     # Пример переменных окружения (без секретов)
├── .gitignore                       # Исключает .env, .venv/, venv/, chroma_db/, .idea/, __pycache__/ и др.
├── config.py                        # Параметры пайплайна и чтение .env
├── evaluate.py                      # Прогон 5 тестовых вопросов и сохранение evaluation_results.md
├── evaluation_results.md            # Результаты прогона на 5 вопросах, оценки и вывод
├── main.py                          # Интерактивный CLI (и одиночные запросы)
├── rag_pipeline.py                  # Загрузка, чанкинг, E5-эмбеддинги, ChromaDB, retrieval, context builder, LLM
├── README.md                        # Описание проекта и инструкция по запуску
├── report_template.md               # Каркас итогового отчёта для сдачи
├── requirements.txt                 # Зависимости Python
└── test_questions.json              # Набор из 5 тестовых вопросов
```

> В Git-репозиторий не входят `.env`, `.venv/`, `chroma_db/` и служебная папка PyCharm `.idea/` — они исключены в `.gitignore` (папки `.venv/`, `chroma_db/` и файл `.env` создаются локально при установке и запуске).

## Зафиксированные параметры пайплайна

| Параметр | Значение |
| --- | --- |
| Python | 3.10+ (локальный запуск проверен на 3.14) |
| Количество документов | 4 (`.md` с YAML-подобными метаданными) |
| Способ чанкинга | По разделам Markdown (`##`) + скользящее окно с overlap по границам предложений/слов |
| `chunk_size` | `500` символов (включая заголовок раздела) |
| `chunk_overlap` | `80` символов |
| Количество чанков | **16** (длина от 328 до 478 символов, среднее 404.0) |
| Embedding-модель | `intfloat/multilingual-e5-small` (через `sentence-transformers`, с префиксами `passage:` и `query:`) |
| Vector store | `ChromaDB` (`PersistentClient`, метрика `cosine` / `hnsw:space: cosine`) |
| `top_k` по умолчанию | `3` (передаётся параметром в `retrieve()` и флагом `--top-k`) |
| Поддержка фильтрации | Да, параметр `where` в `retrieve()` (по `document_name`, `category`, `version`, `section`) |
| LLM (использована в прогоне) | `openai/gpt-oss-20b` через OpenAI-совместимый Groq API (`https://api.groq.com/openai/v1`); также поддерживаются OpenAI (`gpt-4o-mini`), Ollama (`qwen2.5:3b` / `qwen2.5:7b`) и др. |
| `temperature` | `0.0` (минимизация галлюцинаций) |
| `max_tokens` | `1500` (для Groq API; по умолчанию в `config.py` — `500`) |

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

- **Вариант A — Groq API (использован в итоговом прогоне):**
  ```env
  OPENAI_API_KEY=gsk_your_api_key_here
  OPENAI_BASE_URL=[https://api.groq.com/openai/v1](https://api.groq.com/openai/v1)
  LLM_MODEL=openai/gpt-oss-20b
  LLM_MAX_TOKENS=1500
  ```
  *(Если правите существующий `.env`, убедитесь, что строка `LLM_MAX_TOKENS` не дублируется ниже со значением `500`.)*

- **Вариант B — OpenAI API:**
  ```env
  OPENAI_API_KEY=sk-...
  LLM_MODEL=gpt-4o-mini
  ```

- **Вариант C — Локальный Ollama (бесплатно, без внешнего API-ключа):**
  1. Установите [Ollama](https://ollama.com) и скачайте модель: `ollama pull qwen2.5:3b` (или `qwen2.5:7b` при большем объёме VRAM).
  2. В `.env` задайте:
     ```env
     OPENAI_API_KEY=ollama
     OPENAI_BASE_URL=http://localhost:11434/v1
     LLM_MODEL=qwen2.5:3b
     ```

- **Вариант D — Проверка retrieval без LLM-ключа:** просто добавьте флаг `--retrieval-only` (см. ниже).

> **Важно:** при первом запуске `sentence-transformers` скачает модель `intfloat/multilingual-e5-small` (~471 МБ) в локальный кеш Hugging Face. Никогда не добавляйте файл `.env` и реальные ключи в репозиторий или архив!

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

После запуска `python evaluate.py` в корне проекта создаётся/обновляется файл **`evaluation_results.md`** со всеми 5 вопросами, найденными `top_k` чанками (ID, метаданные, текст, `similarity`), ответами LLM и полями для выставления оценки (`корректно` / `частично корректно` / `некорректно`) и комментария.

## Чек-лист перед сдачей задания

- [x] Код RAG-пайплайна приложен (`rag_pipeline.py`, `config.py`, `evaluate.py`, `main.py`).
- [x] База знаний из 4 документов с metadata находится в `data/`.
- [x] Запущен `python evaluate.py` с реальной LLM (`openai/gpt-oss-20b` через Groq API) и сформирован `evaluation_results.md`.
- [ ] Для каждого из 5 вопросов в `evaluation_results.md` заполнены поля «Оценка» и «Комментарий», а также раздел «Краткий вывод».
- [ ] Перед коммитом проверено через `git status`, что в репозиторий не попали `.env`, API-ключи, токены, `.venv/`, `chroma_db/` и `.idea/`.
- [x] В проекте присутствует `.env.example` и этот `README.md`.