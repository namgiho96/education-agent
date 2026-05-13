"""퀴즈 생성 도구 — 구조화 출력으로 안정적인 4지 선다 생성.

Reference ``tutor-agent/tools/quiz_tools.py`` 와 동일한 시그니처.
LLM은 ``education_agent.llm.get_llm`` 으로 가져온다 (테스트에서 모킹 가능).
"""

from __future__ import annotations

from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from education_agent.llm import get_llm


class Question(BaseModel):
    """단일 4지 선다 문제."""

    question: str = Field(description="문제 본문")
    options: list[str] = Field(
        description="정확히 4개의 보기. 'A. ...', 'B. ...' 형식으로 레이블링."
    )
    correct_answer: str = Field(description="정답 (options 중 정확히 하나와 일치)")
    explanation: str = Field(description="정답 풀이 + 다른 보기가 왜 틀렸는지 설명")


class Quiz(BaseModel):
    """전체 퀴즈."""

    topic: str = Field(description="시험 주제")
    questions: list[Question] = Field(description="문제 목록")


@tool
def generate_quiz(
    research_text: str,
    topic: str,
    difficulty: Literal["easy", "medium", "hard"],
    num_questions: int,
) -> Quiz:
    """구조화된 객관식 퀴즈를 생성한다.

    Args:
        research_text: 문제 출제에 사용할 배경 정보 (웹 검색 결과 등).
            비어 있으면 일반 지식으로 출제.
        topic: 시험 주제.
        difficulty: 난이도 — ``"easy"`` / ``"medium"`` / ``"hard"``.
        num_questions: 1~30 사이 자연수.

    Returns:
        ``Quiz`` 객체. 각 ``Question`` 은 보기 4개, 정답, 해설을 포함.
    """
    model = get_llm(temperature=0.3).with_structured_output(Quiz)

    prompt = f"""
{difficulty} 난이도의 '{topic}' 객관식 퀴즈를 {num_questions} 문제로 만들어라.
아래 RESEARCH_INFORMATION을 적극 활용해서 사실 기반으로 출제한다.
각 문제는 한국어로 작성하고, 보기는 정확히 4개로 구성한다.

<RESEARCH_INFORMATION>
{research_text}
</RESEARCH_INFORMATION>
"""
    quiz: Quiz = model.invoke(prompt)  # type: ignore[assignment]
    return quiz
