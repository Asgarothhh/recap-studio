# AI-Meeting-Transcription-and-Analysis-Tool

**Meeting Intelligence** — это мощное десктопное приложение для автоматизации обработки совещаний. Оно извлекает текст из аудио и видео, разделяет голоса спикеров и генерирует интеллектуальное саммари с помощью LLM.

![Логотип приложения](./assets/logo.png)

---

## ✨ Основные возможности
* **Транскрибация:** высокоточное распознавание речи с помощью `WhisperX`.
* **Диаризация:** определение того, кто именно произнес фразу (`WhisperX DiarizationPipeline` + `pyannote`).
* **AI-Суммаризация:** ключевые моменты, решения и задачи через **LangGraph** и локальную чат-модель **Ollama** (см. раздел RAG).
* **Препроцессинг:** очистка аудио от шумов и нормализация громкости.
* **Экспорт:** Сохранение результатов в форматах **PDF**, **DOCX** и **Markdown**.

---

## 🛠 Технологический стек
* **GUI:** PyQt6 (Modern Dark Theme)
* **ML Core:** WhisperX, Faster-Whisper, Pyannote.audio
* **Orchestration:** LangGraph, LangChain Core
* **LLM (саммари):** локальный **Ollama** (`langchain-ollama`; по умолчанию `qwen3.5:2b`, переопределение через `OLLAMA_CHAT_MODEL`)
* **Audio:** FFmpeg, Librosa, Noisereduce

---

## ⚙️ Системные требования

### 1. Установка FFmpeg (Обязательно)
FFmpeg необходим для конвертации медиафайлов. Без него приложение не сможет прочитать видео или аудио.

* **Windows:**
    1. Скачайте сборку с [gyan.dev](https://www.gyan.dev/ffmpeg/builds/).
    2. Распакуйте архив и добавьте путь к папке `bin` в системную переменную **PATH**.
    3. Проверьте установку командой `ffmpeg -version` в терминале.
* **Linux (Ubuntu/Debian):**
    ```bash
    sudo apt update && sudo apt install ffmpeg
    ```
* **macOS:**
    ```bash
    brew install ffmpeg
    ```

### 2. Доступ к моделям Diarization (Hugging Face)
Для работы функции разделения спикеров (чтобы не было `SPEAKER_UNKNOWN`):
1.  Зарегистрируйтесь на [Hugging Face](https://huggingface.co/).
2.  Примите условия лицензии для моделей (нажать **Agree and access repository**):
    * [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
    * [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
3.  Создайте токен доступа в [Settings -> Access Tokens](https://huggingface.co/settings/tokens) (роль: `Read`).

---

## 🚀 Установка и запуск

### 1. Клонирование и окружение
```bash
git clone <ссылка_на_репозиторий>
cd AI-Meeting-Transcription-and-Analysis-Tool
python -m venv venv
```
#### Активация окружения
#### Windows:
```bash
venv\Scripts\activate
```
#### Linux/macOS:
```bash
source venv/bin/activate
```
### 2. Установка зависимостей
```bash
pip install -r requirements.txt
```
### 3. Настройка переменных окружения
Создайте в корне проекта файл `.env` при необходимости:

```
HF_TOKEN=your_huggingface_token_here
```

Для **суммаризации** нужен запущенный [Ollama](https://ollama.com/) и чат-модель, например:

```bash
ollama pull qwen3.5:2b
```

Для опционального in-memory retriever (см. раздел RAG): `ollama pull nomic-embed-text`.

Полезные переменные окружения:

| Переменная | Назначение |
|------------|------------|
| `OLLAMA_CHAT_MODEL` | Чат-модель для саммари (по умолчанию `qwen3.5:2b`) |
| `OLLAMA_EMBED_MODEL` | Embeddings для `src/rag/utils/vector_store.py` (по умолчанию `nomic-embed-text`) |
| `SUMMARY_MERGE_MAX_INPUT_CHARS` | Лимит символов на один промпт при промежуточном слиянии (имеет приоритет над `config.yaml`, если задана) |
| `SUMMARY_MERGE_BATCH_SIZE` | Максимум частичных саммари в одном батче слияния |

### 4. Запуск приложения
```bash
python main.py
```

## 📂 Структура проекта

| Путь | Назначение |
|------|------------|
| `main.py` | Точка входа GUI |
| `src/app.py` | PyQt6: поток обработки, транскрипция, вызов LangGraph, экспорт |
| `src/transcription.py` | WhisperX: транскрибация и диаризация |
| `src/utils.py` | Препроцессинг медиа (очистка аудио) |
| `src/config.py` | Загрузка конфигурации из `config.yaml` |
| `src/config.yaml` | Устройство, пути, диаризация, параметры суммаризации и ChromaDB |
| **`src/rag/`** | **Модуль анализа и суммаризации встреч** |
| `src/rag/graph.py` | LangGraph StateGraph: оркестратор-рабочий паттерн |
| `src/rag/nodes/nodes.py` | Узлы графа: `orchestrator`, `worker`, `synthesizer` |
| `src/rag/models/states.py` | Pydantic-модели: `State`, `ChunkAnalysis`, `FinalReport`, секции |
| `src/rag/utils/llm.py` | LLM-слой: структурированный вывод, парсинг JSON, retry-логика |
| `src/rag/utils/ollama_client.py` | Фабрика `ChatOllama` для LLM-модели |
| `src/rag/utils/chroma_manager.py` | ChromaDB менеджер: хранение и гибридный поиск по встречам |
| `src/rag/utils/chroma.py` | Утилиты для разбиения транскрипта на чанки |

---

## RAG и суммаризация встреч (техническая документация)

В данном приложении реализована **архитектура на основе LangGraph с паттерном "Оркестратор-Рабочий" (Orchestrator-Worker)** для анализа транскриптов встреч. Система разбивает длинный транскрипт на фрагменты, параллельно анализирует каждый фрагмент с помощью LLM, а затем агрегирует результаты в структурированный отчёт. После обработки встреча сохраняется в **ChromaDB** для будущего семантического поиска с учётом важности информации.

### Архитектура системы

```mermaid
flowchart TD
    subgraph Input
        A[Транскрипт встречи]
    end
    
    subgraph Orchestrator-Worker Pattern
        B[Orchestrator<br/>Разбиение на чанки]
        C1[Worker 1<br/>Анализ чанка 1]
        C2[Worker 2<br/>Анализ чанка 2]
        C3[Worker N<br/>Анализ чанка N]
        D[Synthesizer<br/>Агрегация и отчёт]
    end
    
    subgraph ChromaDB
        E[Сохранение встречи<br/>с эмбеддингами]
        F[Гибридный поиск<br/>семантика + важность]
    end
    
    A --> B
    B --> C1
    B --> C2
    B --> C3
    C1 --> D
    C2 --> D
    C3 --> D
    D --> E
    E <--> F
```

### Поток данных (от аудио до отчёта)

1. **`ProcessingThread.run()`** (`src/app.py`) получает транскрипт с диаризацией в формате `SPEAKER: текст`.
2. Инициализируется состояние LangGraph с транскриптом, картой спикеров и конфигурацией.
3. **Orchestrator** разбивает транскрипт на чанки (~150-1200 слов в зависимости от `transcript_chunk_size`).
4. **Workers** параллельно анализируют каждый чанк через `Send()` (fan-out паттерн LangGraph), извлекая:
   - **Задачи (tasks)** — обязательства, обещания, намерения
   - **Решения (decisions)** — согласованные позиции, утверждения, выборы
   - **Идеи (ideas)** — предложения, гипотезы, улучшения
   - **Действия (actions)** — выполненные или запланированные шаги
5. **Synthesizer** агрегирует все извлечённые элементы, генерирует executive summary и сохраняет встречу в ChromaDB.

### LangGraph: состояние, узлы и рёбра

Граф определяется в **`src/rag/graph.py`** с использованием [LangGraph StateGraph](https://langchain-ai.github.io/langgraph/concepts/low_level/):

**Состояние (`State` TypedDict):**
```python
class State(TypedDict):
    topic: str                      # Тема встречи
    transcript: str                 # Полный транскрипт
    speaker_map: Dict[str, str]     # Карта спикеров ID → Имя
    summarization_cfg: Dict[str, Any]  # Параметры суммаризации
    chunks: List[str]               # Разбиение на фрагменты
    chunk_ids: List[str]            # ID фрагментов
    completed_sections: Annotated[List[ChunkAnalysis], operator.add]  # Результаты workers
    final_report: Optional[FinalReport]  # Финальный отчёт
    processing_errors: List[str]    # Ошибки обработки
    status: Literal["pending", "processing", "completed", "failed"]
```

**Узлы графа:**

| Узел | Функция | Описание |
|------|---------|----------|
| `orchestrator` | `src/rag/nodes/nodes.py` | Разбивает транскрипт на чанки через `chunk_transcript_by_speaker()`, вычисляет размер окна |
| `worker` | `src/rag/nodes/nodes.py` | Анализирует отдельный чанк с контекстом предыдущего фрагмента (sliding window 150 слов) |
| `synthesizer` | `src/rag/nodes/nodes.py` | Агрегирует результаты, генерирует summary, сохраняет в ChromaDB |

**Маршрутизация:**
- `START` → `orchestrator`
- `orchestrator` → `assign_workers()` → `Send("worker", {...})` для каждого чанка (fan-out)
- `worker` → `synthesizer` (все workers сходятся)
- `synthesizer` → `END`

### ChromaDB интеграция

**`src/rag/utils/chroma_manager.py`** реализует класс `MeetingChromaDB` для хранения и поиска по встречам:

**Ключевые особенности:**
1. **Гибридный поиск**: комбинация семантической схожести (cosine similarity) и оценки важности фрагмента
2. **Эмбеддинги**: используется `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` для мультиязычных эмбеддингов
3. **Расчёт важности**: анализируются индикаторы важности (решения, задачи, дедлайны, проблемы, идеи), наличие конкретных действий, цифр, дат
4. **Персистентность**: данные сохраняются в `chroma_meeting_transcripts/` (настраивается в `config.yaml`)

**Основные методы:**
- `add_meeting()` — сохранение встречи с разбивкой на фрагменты по спикерам, расчётом важности и извлечением ключевых фраз
- `search_meetings()` — поиск с фильтрами по спикеру, дате, теме и порогу важности
- `get_similar_meetings()` — поиск похожих встреч по семантической близости
- `get_meeting_summary()` — получение сводки по встрече

**См. официальную документацию ChromaDB:**
- [PersistentClient](https://docs.trychroma.com/docs/run_chroma/client-server) — персистентное хранилище
- [Collections](https://docs.trychroma.com/docs/use_collections) — управление коллекциями
- [Filtering](https://docs.trychroma.com/docs/guides/filtering) — where-фильтры для метаданных

### Sliding Window контекст

Для обеспечения связности анализа между соседними чанками реализован механизм **sliding window**:
- Каждый worker получает последние **150 слов** предыдущего чанка как контекст
- Это позволяет корректно интерпретировать обрывки фраз и поддерживать контекст диалога
- Реализовано в `assign_workers()` функции в `src/rag/nodes/nodes.py`

### Структурированный вывод (Structured Output)

**`src/rag/utils/llm.py`** обеспечивает надёжный парсинг JSON-ответов от LLM:

**Модели данных (`src/rag/models/states.py`):**
- `ChunkAnalysis` — результат анализа одного чанка (tasks, decisions, ideas, actions)
- `FinalProtocol` — финальный отчёт со структурированными секциями
- `TaskSection`, `DecisionSection`, `IdeaSection`, `ActionSection` — детализированные секции с полями `text` (прямая цитата) и `summary` (развёрнутое описание)

**Механизм парсинга:**
1. LLM получает инструкцию возвращать строго валидный JSON
2. Ответ проходит через `_strip_code_fences()` для удаления markdown-обёрток
3. `_extract_json_from_response()` извлекает JSON даже из частично повреждённых ответов
4. `_safe_model_parse()` валидирует через Pydantic модели
5. При неудаче — возврат пустых структур вместо исключения (graceful degradation)

### Конфигурация (`src/config.yaml`)

Секция **`summarization`**:
```yaml
summarization:
  transcript_chunk_size: 7000    # Размер чанка в словах
  transcript_chunk_overlap: 400  # Перекрытие между чанками
```

Секция **`chroma`**:
```yaml
chroma:
  persist_directory: "chroma_meeting_transcripts"  # Путь к базе ChromaDB
```

### Переменные окружения

| Переменная | По умолчанию | Описание |
|------------|--------------|----------|
| `OLLAMA_CHAT_MODEL` | `qwen3.5:4b` | Модель для генерации отчётов |
| `OLLAMA_RETRY_ATTEMPTS` | `3` | Количество попыток при сбое LLM |
| `OLLAMA_RETRY_DELAY` | `5` | Задержка между попытками (сек) |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Модель для эмбеддингов (если используется) |

### Тесты

Smoke-тесты графа:
```bash
python -m unittest tests.smoke_test_summarization_graph -v
```

Интеграционные тесты ChromaDB:
```bash
python -m unittest tests.test_chroma_integration -v
```

## ⚠️ Решение проблем

### Диагностика Ollama
Для автоматической проверки работоспособности Ollama запустите скрипт диагностики:
```bash
python check_ollama.py
```
Скрипт проверит:
- Установлен ли Ollama
- Запущен ли демон Ollama
- Установлена ли необходимая модель
- Работоспособность модели (тестовый запрос)
- Переменные окружения
- Python зависимости

### Ollama / саммари
Если вы видите ошибки типа:
```
Warning: Failed to parse LLM response: Expecting value: line 1 column 1 (char 0)
Raw response: None
Warning: LLM returned invalid JSON. Returning empty ChunkAnalysis
```

Это означает, что Ollama не возвращает корректный ответ. Возможные причины и решения:

1. **Ollama не запущен:**
   ```bash
   ollama serve
   ```

2. **Модель не установлена:**
   ```bash
   ollama list  # Проверить установленные модели
   ollama pull qwen3.5:4b  # Установить модель по умолчанию
   ```

3. **Превышен таймаут запроса:**
   Увеличьте таймаут через переменную окружения:
   ```bash
   set OLLAMA_TIMEOUT=180  # Windows
   export OLLAMA_TIMEOUT=180  # Linux/macOS
   ```

4. **Недостаточно попыток:**
   Увеличьте количество попыток:
   ```bash
   set OLLAMA_RETRY_ATTEMPTS=5  # Windows
   export OLLAMA_RETRY_ATTEMPTS=5  # Linux/macOS
   ```

5. **Модель не отвечает:**
   Попробуйте переустановить модель:
   ```bash
   ollama rm qwen3.5:4b
   ollama pull qwen3.5:4b
   ```

6. **Недостаточно памяти:**
   Используйте меньшую модель (например, `qwen3.5:2b`):
   ```bash
   ollama pull qwen3.5:2b
   set OLLAMA_CHAT_MODEL=qwen3.5:2b  # Windows
   export OLLAMA_CHAT_MODEL=qwen3.5:2b  # Linux/macOS
   ```

### Переменные окружения для Ollama
| Переменная | Значение по умолчанию | Описание |
|------------|----------------------|----------|
| `OLLAMA_CHAT_MODEL` | `qwen3.5:4b` | Модель для генерации саммари |
| `OLLAMA_TIMEOUT` | `120` | Таймаут запроса в секундах |
| `OLLAMA_RETRY_ATTEMPTS` | `3` | Количество попыток при сбое |
| `OLLAMA_RETRY_DELAY` | `5` | Задержка между попытками (сек) |
| `OLLAMA_CONTEXT_SIZE` | `16384` | Размер контекстного окна |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Модель для эмбеддингов |

### `SPEAKER_UNKNOWN`
Проверьте `HF_TOKEN` и доступ к моделям `pyannote/*` (см. раздел выше), затем перезапустите приложение.

### Ошибка `torch/torchaudio/torchvision` или `torchcodec`
Установите версии из `requirements.txt` в чистом окружении (`python -m venv .venv` и `pip install -r requirements.txt`).

### Ошибка загрузки медиа
Убедитесь, что `ffmpeg` доступен из терминала (`ffmpeg -version`), и что файл не занят другой программой.

### Низкая скорость на CPU
В `src/config.yaml` установите `models.whisper: small` или `base` и `compute_type: int8`.
