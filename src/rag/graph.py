from langgraph.graph import StateGraph, START, END

from src.rag.models.states import ComplexAgentState
from src.rag.nodes.nodes import (
    preprocessing_node,
    analyzer_node,
    chunk_analyzer_node,
    router_node,
    compiler_node,
    route_after_evaluation,
)


def build_graph():
    workflow = StateGraph(ComplexAgentState)

    workflow.add_node("preprocess", preprocessing_node)
    workflow.add_node("analyzer", analyzer_node)
    workflow.add_node("chunk_analyzer", chunk_analyzer_node)
    workflow.add_node("router", router_node)
    workflow.add_node("compiler", compiler_node)

    workflow.add_edge(START, "preprocess")
    workflow.add_edge("preprocess", "analyzer")
    workflow.add_edge("analyzer", "router")
    workflow.add_edge("chunk_analyzer", "router")

    workflow.add_conditional_edges(
        "router",
        route_after_evaluation,
        {
            "finalize": "compiler",
            "refine_analysis": "analyzer",
            "chunk_review": "chunk_analyzer",
        },
    )

    workflow.add_edge("compiler", END)
    return workflow.compile()


app = build_graph()
