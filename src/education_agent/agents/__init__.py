"""4명의 교육 에이전트 빌더.

Reference ``tutor-agent/agents/`` 와 동일 구조:
- ``classification_agent`` — 학습자 진단 후 적절한 워커로 transfer
- ``teacher_agent`` — 구조적 단계별 설명
- ``feynman_agent`` — 학습자가 직접 설명하게 만드는 검증 패턴
- ``quiz_agent`` — 검색 → 길이 협의 → 구조화된 퀴즈 출제·채점
"""

from education_agent.agents.classification import build_classification_agent
from education_agent.agents.feynman import build_feynman_agent
from education_agent.agents.quiz import build_quiz_agent
from education_agent.agents.teacher import build_teacher_agent

__all__ = [
    "build_classification_agent",
    "build_feynman_agent",
    "build_quiz_agent",
    "build_teacher_agent",
]
