"""교육 에이전트 메인 그래프.

Reference ``tutor-agent/main.py`` 의 구조 그대로:

    START --(router_check)--> classification_agent --(transfer_to_agent)--> {teacher | feynman | quiz}
                              └─> END

``router_check`` 가 ``state["current_agent"]`` 를 보고 매 턴 진입점을 결정한다.
이전 턴에서 ``transfer_to_agent("quiz_agent")`` 가 호출됐다면, 다음 턴은
``classification`` 을 거치지 않고 바로 ``quiz_agent`` 로 들어간다.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from education_agent.agents import (
    build_classification_agent,
    build_feynman_agent,
    build_quiz_agent,
    build_teacher_agent,
)
from education_agent.state import EducationState


def router_check(state: EducationState) -> str:
    """``current_agent`` 가 비어 있으면 classification 으로 진입."""
    return state.get("current_agent", "classification_agent")


def build_graph(use_memory: bool = True, model=None):
    """교육 에이전트 그래프를 컴파일해 반환.

    Args:
        use_memory: ``True`` 면 ``MemorySaver`` 체크포인터 부착 (멀티턴 대화 유지).
        model: 테스트에서 LLM 주입용. ``None`` 이면 기본 ``get_llm()``.
    """
    classification = build_classification_agent(model=model)
    teacher = build_teacher_agent(model=model)
    feynman = build_feynman_agent(model=model)
    quiz = build_quiz_agent(model=model)

    builder = StateGraph(EducationState)

    builder.add_node(
        "classification_agent",
        classification,
        destinations=("teacher_agent", "feynman_agent", "quiz_agent"),
    )
    builder.add_node("teacher_agent", teacher)
    builder.add_node("feynman_agent", feynman)
    builder.add_node("quiz_agent", quiz)

    builder.add_conditional_edges(
        START,
        router_check,
        [
            "classification_agent",
            "teacher_agent",
            "feynman_agent",
            "quiz_agent",
        ],
    )
    # classification 은 transfer_to_agent 로만 다른 곳으로 가야 하므로 END 로 닫음.
    # 워커들도 명시적으로 END 로 닫는다 (Command 가 있으면 그쪽이 우선).
    builder.add_edge("classification_agent", END)
    builder.add_edge("teacher_agent", END)
    builder.add_edge("feynman_agent", END)
    builder.add_edge("quiz_agent", END)

    checkpointer = MemorySaver() if use_memory else None
    return builder.compile(checkpointer=checkpointer)


def run_once(user_message: str, thread_id: str = "default") -> dict:
    """단일 메시지로 그래프를 한 번 실행 — CLI/스모크 테스트 용."""
    graph = build_graph()
    config = {"configurable": {"thread_id": thread_id}}
    return graph.invoke(
        {
            "messages": [HumanMessage(content=user_message)],
            "current_agent": "classification_agent",
        },
        config=config,
    )
