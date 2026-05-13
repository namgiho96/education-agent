"""공용 도구 — agent 핸드오프와 웹 검색.

Reference ``tutor-agent/tools/shared_tools.py`` 와 동일한 인터페이스를 유지하되,
검색은 Firecrawl 대신 무료 도구인 DuckDuckGo (``ddgs`` 패키지)를 사용한다.
나중에 Firecrawl 키가 있으면 ``web_search_tool`` 본문만 갈아끼우면 된다.
"""

from __future__ import annotations

from typing import Any

from ddgs import DDGS
from langchain_core.tools import tool
from langgraph.types import Command


@tool
def transfer_to_agent(agent_name: str):
    """다른 에이전트로 작업을 넘긴다.

    Args:
        agent_name: 이동할 에이전트 이름. ``"classification_agent"``,
            ``"teacher_agent"``, ``"feynman_agent"``, ``"quiz_agent"`` 중 하나.
    """
    return Command(
        goto=agent_name,
        graph=Command.PARENT,
        update={
            "current_agent": agent_name,
        },
    )


@tool
def web_search_tool(query: str) -> list[dict[str, Any]] | str:
    """DuckDuckGo 웹 검색을 수행한다.

    Args:
        query: 검색어.

    Returns:
        ``[{"title": ..., "url": ..., "snippet": ...}, ...]`` 형식의 결과 목록.
        실패하면 에러 문자열을 돌려준다.
    """
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5))
    except Exception as exc:  # noqa: BLE001 — 도구는 LLM이 다뤄야 하므로 메시지로 반환
        return f"검색 도구 오류: {exc}"

    if not results:
        return "검색 결과가 없습니다."

    return [
        {
            "title": r.get("title", ""),
            "url": r.get("href", ""),
            "snippet": r.get("body", ""),
        }
        for r in results
    ]
