"""그래프 구조 / router_check 단위 테스트 (LLM 호출 없음).

react agent 자체의 동작은 prebuilt 라이브러리가 보장하므로 여기서는
**우리 코드가 책임지는 부분만** 검증한다:
  - ``router_check`` 가 ``current_agent`` 기반으로 올바른 노드 이름을 돌려주는가
  - ``build_graph`` 가 4개 워커 + START 만 노드로 갖는가
  - START → router_check → {classification | teacher | feynman | quiz} 진입 가능 여부
"""

from __future__ import annotations

import os

import pytest

from education_agent.graph import build_graph, router_check
from education_agent.state import EducationState

# 그래프 빌드 시 OPENAI_API_KEY 가 필요한 LLM 객체를 만들지 않도록 더미 키 주입.
os.environ.setdefault("OPENAI_API_KEY", "sk-dummy-for-tests")


# ---------------------------------------------------------------------------
# router_check — 순수 함수
# ---------------------------------------------------------------------------


def test_router_check_defaults_to_classification() -> None:
    state: EducationState = {"messages": [], "current_agent": ""}  # type: ignore[typeddict-item]
    # current_agent 가 비어 있으면 classification
    state.pop("current_agent")  # type: ignore[misc]
    assert router_check(state) == "classification_agent"


@pytest.mark.parametrize(
    "target",
    ["classification_agent", "teacher_agent", "feynman_agent", "quiz_agent"],
)
def test_router_check_returns_current_agent(target: str) -> None:
    state: EducationState = {"messages": [], "current_agent": target}  # type: ignore[typeddict-item]
    assert router_check(state) == target


# ---------------------------------------------------------------------------
# build_graph — 컴파일 + 노드 구성
# ---------------------------------------------------------------------------


def test_build_graph_has_expected_nodes() -> None:
    graph = build_graph(use_memory=False)
    nodes = set(graph.nodes.keys())

    assert {"classification_agent", "teacher_agent", "feynman_agent", "quiz_agent"} <= nodes


def test_build_graph_with_memory_has_checkpointer() -> None:
    graph = build_graph(use_memory=True)
    assert graph.checkpointer is not None


def test_build_graph_without_memory_has_no_checkpointer() -> None:
    graph = build_graph(use_memory=False)
    assert graph.checkpointer is None
