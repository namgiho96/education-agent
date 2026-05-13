"""교육 에이전트 그래프 공유 상태.

Reference ``tutor-agent/main.py`` 의 ``TutorState`` 와 동일 구조.
"""

from __future__ import annotations

from langgraph.graph import MessagesState


class EducationState(MessagesState):
    """그래프 공유 상태.

    Fields:
        messages: 누적 대화 (``MessagesState`` 가 add_messages reducer 제공).
        current_agent: 현재 진입 중인 에이전트 이름. ``router_check`` 가 이 값을 보고
            START 직후 어디로 분기할지 결정한다. 초깃값은 ``classification_agent``.
    """

    current_agent: str
