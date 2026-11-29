import re
from typing import Dict, Any, List, Optional, Literal

from langchain_core.tools import StructuredTool, tool
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field


SPEAKER_PATTERN = re.compile(
    r"^(?:\d+\s*)?(?:\*\*)?(?P<speaker>Участник\s+\d+|SPEAKER[_\s]?\d+|SPEAKER_UNKNOWN)(?:\*\*)?"
    r"(?:\s*\[\s*(?P<start>[\d.:]+)\s*[-–]\s*(?P<end>[\d.:]+)\s*\])?\s*:\s*(?P<text>.*)$",
    re.IGNORECASE,
)


@tool("split_transcript_into_chunks")
async def split_transcript_into_chunks(
    transcript: str,
    chunks_size: int = 2000,
    chunk_overlap: int = 300
) -> List[Dict[str, Any]]:
    """Разбивает длинный транскрипт деловой встречи на управляемые фрагменты
    с сохранением контекста для пошагового анализа вышестоящим процессом.

    Args:
        transcript: Текст транскрипта с репликами участников и таймкодами.
        chunks_size: Максимальный размер одного фрагмента в символах.
        chunk_overlap: Размер перекрытия между соседними фрагментами для сохранения контекста.
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunks_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = splitter.split_text(transcript)

    return [
        {
            "chunk_index": i + 1,
            "total_chunks": len(chunks),
            "content": chunk
        }
        for i, chunk in enumerate(chunks)
    ]


def _normalize_speaker(speaker: str) -> str:
    speaker = (speaker or "").strip()
    speaker = re.sub(r"^SPEAKER\s+(\d+)$", r"SPEAKER_\1", speaker, flags=re.IGNORECASE)
    if speaker.upper().startswith("SPEAKER"):
        return speaker.upper().replace(" ", "_")
    return speaker


def _format_merged_block(
    speaker: str,
    start: Optional[str],
    end: Optional[str],
    text_parts: List[str],
    keep_timestamps: bool,
) -> str:
    full_text = re.sub(r"\s+", " ", " ".join(text_parts)).strip()
    if keep_timestamps and start is not None and end is not None:
        return f"{speaker} [{start} - {end}]: {full_text}"
    return f"{speaker}: {full_text}"


@tool("preprocess_transcript")
async def preprocess_transcript(transcript: str, keep_timestamps: bool = True) -> str:
    """Выполняет очистку текста от лишних символов и артефактов на стыке цифр и текста,
    соединяет последовательные реплики одного спикера, фильтрует и нормирует таймкоды реплик.

    Args:
        transcript: Текст транскрипта с репликами участников и таймкодами.
        keep_timestamps: Сохранять таймкоды скленных реплик в транскрипте.
    """

    text = (transcript or "").replace("\t", " ").replace("\xa0", " ")
    if not text.strip():
        return transcript

    merged_blocks: List[str] = []
    current_speaker = None
    current_start = None
    current_end = None
    current_text_parts: List[str] = []
    parsed_any = False

    def flush():
        if current_speaker is None:
            return
        merged_blocks.append(
            _format_merged_block(
                current_speaker,
                current_start,
                current_end,
                current_text_parts,
                keep_timestamps,
            )
        )

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        match = SPEAKER_PATTERN.match(line)
        if not match:
            if current_speaker is not None:
                leftover = re.sub(r"^\d+(?=[а-яА-Яa-zA-Z])", "", line).strip()
                if leftover:
                    current_text_parts.append(leftover)
            else:
                merged_blocks.append(line)
            continue

        parsed_any = True
        speaker = _normalize_speaker(match.group("speaker"))
        start = match.group("start")
        end = match.group("end")
        utt_text = (match.group("text") or "").strip()
        utt_text = re.sub(r"^\d+(?=[а-яА-Яa-zA-Z])", "", utt_text).strip()

        if speaker == current_speaker:
            if end:
                current_end = end
            elif current_end is None:
                current_end = end
            if utt_text:
                current_text_parts.append(utt_text)
            continue

        flush()
        current_speaker = speaker
        current_start = start
        current_end = end
        current_text_parts = [utt_text] if utt_text else []

    flush()

    if not parsed_any:
        return transcript

    return "\n".join(merged_blocks)


@tool
def write_todos(todos: List[dict]) -> str:
    """
    Создает или обновляет список задач для отслеживания прогресса многошагового анализа.
    Каждая задача содержит 'content' (текст) и 'status' ('pending', 'in_progress', 'completed').
    """
    active_tasks = [t.get("content") for t in todos if t.get("status") == "in_progress"]
    completed_tasks = [t.get("content") for t in todos if t.get("status") == "completed"]
    return f"Список задач обновлен. Завершено: {len(completed_tasks)}, Активных: {len(active_tasks)}."


analyzer_tools = [split_transcript_into_chunks, write_todos]


class RouteDecision(BaseModel):
    route: Literal["finalize", "refine_analysis", "chunk_review"] = Field(
        description=(
            'Выбранный маршрут: "finalize" — завершить, '
            '"refine_analysis" — точечная доработка, '
            '"chunk_review" — повторный анализ по частям.'
        )
    )
    quality_score: int = Field(default=10, ge=1, le=10, description="Оценка качества отчёта от 1 до 10")
    reasoning: str = Field(default="", description="Обоснование выбранного маршрута и оценки")
    error_details: str = Field(default="", description="Ошибки и конкретные замечания для аналитика")


class RoutingTool:
    """
    Инструмент, фиксирующий решение LLM о маршрутизации.
    Выбранный маршрут сохраняется и может быть прочитан
    рабочим процессом LangGraph для определения следующего узла.
    """

    ALLOWED_ROUTES = ("finalize", "refine_analysis", "chunk_review")

    def __init__(self):
        self._route: Optional[str] = None
        self.reasoning: Optional[str] = None
        self.error_details: Optional[str] = None
        self.select_route_tool = StructuredTool.from_function(
            name="select_route",
            description=(
                "Воспользуйтесь этим инструментом, чтобы выбрать путь, "
                "по которому должен следовать рабочий процесс."
            ),
            func=self.select_route,
            args_schema=RouteDecision,
        )

    @property
    def route(self) -> Optional[str]:
        return self._route

    def reset(self) -> None:
        self._route = None
        self.reasoning = None
        self.error_details = None

    def select_route(
        self,
        route: Optional[str] = None,
        quality_score: int = 10,
        reasoning: Optional[str] = None,
        error_details: Optional[str] = None,
    ) -> str:
        """
        Воспользуйтесь этим инструментом, чтобы выбрать путь,
        по которому должен следовать рабочий процесс.

        Args:
            route: Выбранный маршрут ("finalize" — для завершения,
                   "refine_analysis" — для доработки и исправления неточностей/галлюцинаций,
                   "chunk_review" — для повторного анализа по частям).
            quality_score: Оценка качества отчёта аналитика от 1 до 10.
            reasoning: Обоснование выбранного маршрута и оценки.
            error_details: Если маршрутизация не удалась, объясните причину.
        """
        self.reasoning = reasoning
        self.error_details = error_details

        chosen = (route or "").strip()
        if chosen not in self.ALLOWED_ROUTES:
            chosen = "refine_analysis" if quality_score < 7 else "finalize"

        if chosen == "finalize" and quality_score < 7:
            chosen = "refine_analysis"

        self._route = chosen
        return (
            f"Выбранный путь рабочего процесса: {chosen} "
            f"(оценка {quality_score}/10)"
        )
