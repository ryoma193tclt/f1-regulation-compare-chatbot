from __future__ import annotations

import operator
from typing import Annotated, List, Literal, TypedDict
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from ..services.compare_service import compare_lightrag

class State(TypedDict):
    nlist : Annotated[list[str], operator.add]

class CompareState(TypedDict):
    query: str
    answer: str
    trace: Annotated[list[dict], operator.add]

#グラフ構築

async def compare_node(state: CompareState) -> dict:
    answer = await compare_lightrag(state["query"])
    return {
        "answer": answer,
        "trace": [{
            "name": "compare_node",
            "query": state["query"],
            "answer_chars": len(answer),

        }]
    }
def build_compare_graph():
    graph = StateGraph(CompareState)

    graph.add_node("compare", compare_node)
    graph.add_edge(START, "compare")
    graph.add_edge("compare", END)

    return graph.compile()

_compare_app = None

def get_compare_app():
    global _compare_app
    if _compare_app is None:
        _compare_app = build_compare_graph()
    return _compare_app



