import logging

from langchain_core.messages import AIMessage, HumanMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.rag.models.states import ComplexAgentState, ComplexTranscriptSummary
from src.rag.nodes.agents import AnalyzerAgent, RouterAgent, ReportCompiler
from src.rag.utils.prompts import ANALYZER_SYSTEM_PROMPT, ROUTER_SYSTEM_PROMPT
from src.rag.utils.tools import preprocess_transcript, analyzer_tools, RoutingTool
from src.rag.utils.llm import get_llm
from src.utils import apply_meeting_date_to_markdown

log = logging.getLogger(__name__)

routing_tool = RoutingTool()

analyzer_agent = AnalyzerAgent(
    llm=get_llm(),
    tools=analyzer_tools,
    prompt=ANALYZER_SYSTEM_PROMPT
)

router_agent = RouterAgent(
    llm=get_llm(temperature=0.0),
    routing_tool=routing_tool,
    prompt=ROUTER_SYSTEM_PROMPT
)

compiler_agent = ReportCompiler(
    llm=get_llm(temperature=0.0),
    schema=ComplexTranscriptSummary
)


def _meeting_date_prefix(state: ComplexAgentState) -> str:
    meeting_date = (state.get("meeting_date") or "").strip()
    if not meeting_date:
        return ""
    return (
        f"ДАТА ВСТРЕЧИ, ЗАДАННАЯ ПОЛЬЗОВАТЕЛЕМ: {meeting_date}\n"
        "Используй эту дату в метаданных отчёта, если дата не названа в транскрипте явно.\n\n"
    )


async def preprocessing_node(state: ComplexAgentState):
    routing_tool.reset()
    raw_transcript = state.get("transcript", "")

    cleaned_transcript = await preprocess_transcript.ainvoke(
        {"transcript": raw_transcript, "keep_timestamps": True}
    )
    return {"transcript": cleaned_transcript}


async def analyzer_node(state: ComplexAgentState):
    """
    Узел аналитика. Читает транскрипт (и фидбек, если была ошибка),
    запускает внутренний цикл AnalyzerAgent и сохраняет результат в messages.
    """

    transcript = state.get("transcript", "")
    attempts = state.get("extraction_attempts", 0)
    feedback = state.get("validation_feedback", [])

    context = _meeting_date_prefix(state) + transcript
    if feedback:
        context = (
            f"{_meeting_date_prefix(state)}"
            f"ИСХОДНЫЙ ТЕКСТ:\n{transcript}\n\nЗАМЕЧАНИЯ КОНТРОЛЯ КАЧЕСТВА:\n"
        )
        context += "\n".join(feedback)
        context += "\nВнеси исправления в свой предыдущий анализ, опираясь на эти замечания."

    log.info("--- [Node] Analyzer (Попытка %s) ---", attempts + 1)
    analysis_text = await analyzer_agent.analyze(context)

    return {
        "messages": [AIMessage(content=analysis_text, name="analyzer")],
        "extraction_attempts": attempts + 1
    }


async def chunk_analyzer_node(state: ComplexAgentState):
    """
    Узел для обработки длинных транскриптов по частям.
    Оптимизировано под диалоги: режем по сменам реплик и сохраняем большой нахлест.
    """

    transcript = state.get("transcript", "")
    attempts = state.get("extraction_attempts", 0)
    feedback = state.get("validation_feedback", [])

    log.info("--- [Node] Chunk Analyzer (Попытка %s) ---", attempts + 1)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=4000,
        chunk_overlap=1000,
        separators=["\n\n", "\n", "? ", "! ", ". ", " "]
    )
    chunks = splitter.split_text(transcript)
    partial_summaries = []

    for i, chunk in enumerate(chunks, 1):
        log.info("  -> Анализ фрагмента %s из %s...", i, len(chunks))
        chunk_context = (
            f"{_meeting_date_prefix(state)}"
            f"СИСТЕМНОЕ УКАЗАНИЕ: Проанализируй часть {i} из {len(chunks)} длинного транскрипта встречи.\n"
            "Извлеки основные темы, решения и задачи только из этого фрагмента. Не выдумывай факты.\n"
            "Сохраняй таймкоды реплик, если они есть во фрагменте.\n\n"
            f"ФРАГМЕНТ ТРАНСКРИПТА:\n{chunk}"
        )
        res = await analyzer_agent.analyze(chunk_context)
        partial_summaries.append(f"### ИТОГИ ЧАСТИ {i}:\n{res}")

    log.info("  -> Синтез финального анализа...")
    synthesis_context = (
        f"{_meeting_date_prefix(state)}"
        "СИСТЕМНОЕ УКАЗАНИЕ: Ниже представлены результаты пошагового анализа фрагментов длинной встречи.\n"
        "Твоя задача — объединить их в единый JSON согласно схеме.\n\n"
        "КРИТИЧЕСКИ ВАЖНЫЕ ТРЕБОВАНИЯ:\n"
        "1. executive_summary: Обязательно напиши краткое резюме всей встречи (3-4 предложения), даже если его не было в частях. Синтезируй его сам.\n"
        "2. meeting_goal: Сформулируй главную цель встречи исходя из обсуждаемых задач.\n"
        "3. roles: Если роли участников не названы прямо, сделай логический вывод из их реплик "
        "(например: ставит задачи -> Руководитель/Менеджер; пишет код -> Разработчик; настраивает сервер -> Системный администратор).\n"
        "4. Сохраняй таймкоды решений и этапов, если они встречались в частях.\n\n"
    )

    if feedback:
        synthesis_context += "ЗАМЕЧАНИЯ ОТ КОНТРОЛЯ КАЧЕСТВА (учесть при сборке):\n" + "\n".join(feedback) + "\n\n"

    synthesis_context += "РЕЗУЛЬТАТЫ ПО ЧАСТЯМ:\n" + "\n\n".join(partial_summaries)

    final_analysis = await analyzer_agent.analyze(synthesis_context)

    return {
        "messages": [AIMessage(content=final_analysis, name="chunk_analyzer")],
        "extraction_attempts": attempts + 1
    }


async def router_node(state: ComplexAgentState):
    """
    Узел-оценщик. Вызывает RouterAgent.
    """

    log.info("--- [Node] Router / Evaluator ---")

    transcript = state.get("transcript", "")
    last_analysis = state["messages"][-1].content if state.get("messages") else ""

    evaluation_context = (
        f"ИСХОДНЫЙ ТРАНСКРИПТ ВСТРЕЧИ:\n{transcript}\n\n"
        f"РЕЗУЛЬТАТ АНАЛИЗА ДЛЯ ПРОВЕРКИ:\n{last_analysis}"
    )
    route = await router_agent.decide(evaluation_context)

    updates = {}
    if route in ["refine_analysis", "chunk_review"]:
        updates["requires_refinement"] = True
        updates["error_count"] = state.get("error_count", 0) + 1

        reason = getattr(routing_tool, "reasoning", "Не указано")
        errors = getattr(routing_tool, "error_details", "Не указано")

        updates["validation_feedback"] = [
            f"Выбран маршрут: {route}.",
            f"Обоснование: {reason}",
            f"Ошибки: {errors}"
        ]
    else:
        updates["requires_refinement"] = False
        updates["validation_feedback"] = []

    return updates


async def compiler_node(state: ComplexAgentState):
    """
    Узел финальной сборки Markdown-отчета.
    """
    log.info("--- [Node] Report Compiler ---")

    analysis_result = state["messages"][-1].content if state.get("messages") else ""
    meeting_date = (state.get("meeting_date") or "").strip()

    user_date_hint = ""
    if meeting_date:
        user_date_hint = (
            f"Дата встречи, заданная пользователем (подставь в поле date, "
            f"если в анализе дата отсутствует): {meeting_date}\n\n"
        )

    messages = [
        HumanMessage(
            content=(
                "Скомпилируй итоговый отчет на основе результатов анализа:\n\n"
                f"{user_date_hint}{analysis_result}"
            )
        )
    ]

    try:
        markdown_report = await compiler_agent.compile(messages, fallback_date=meeting_date)
    except Exception as exc:
        log.exception("Сборка структурированного отчёта не удалась, используем сырой анализ: %s", exc)
        markdown_report = str(analysis_result or "")
        if meeting_date:
            markdown_report = apply_meeting_date_to_markdown(
                markdown_report,
                meeting_date,
                overwrite=False,
            )

    ext_data = dict(state.get("extraction_data") or {})
    ext_data["final_report"] = markdown_report

    return {
        "extraction_data": ext_data,
        "processing_complete": True,
        "messages": [AIMessage(content=markdown_report, name="report_compiler")]
    }


def route_after_evaluation(state: ComplexAgentState) -> str:
    """
    Читает выбранный маршрут и направляет граф в соответствующий узел.
    """

    if state.get("extraction_attempts", 0) >= 3:
        log.info("--- [Edge] Достигнут лимит попыток. Принудительный finalize ---")
        return "finalize"

    route = routing_tool.route

    if route == "finalize":
        log.info("--- [Edge] Переход к сборке (finalize) ---")
        return "finalize"
    if route == "refine_analysis":
        log.info("--- [Edge] Возврат на точечную доработку (refine_analysis) ---")
        return "refine_analysis"
    if route == "chunk_review":
        log.info("--- [Edge] Возврат на обработку по чанкам (chunk_review) ---")
        return "chunk_review"
    return "finalize"
