"""AI-as-judge 평가 — teacher_agent 응답이 학습 목적에 부합하는지 LLM이 채점.

⚠️ 실제 OpenAI API 호출. ``RUN_LLM_JUDGE=1`` + ``OPENAI_API_KEY`` 일 때만 실행.
"""

from __future__ import annotations

import os

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from education_agent.agents import build_teacher_agent
from education_agent.llm import get_llm

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LLM_JUDGE") != "1" or not os.getenv("OPENAI_API_KEY"),
    reason="LLM judge 테스트는 RUN_LLM_JUDGE=1 + OPENAI_API_KEY 일 때만 실행",
)


class JudgeVerdict(BaseModel):
    score: int = Field(ge=1, le=5, description="1=매우 부적합, 5=매우 적합")
    reason: str
    has_analogy: bool = Field(description="비유 또는 구체 예시 포함 여부")
    has_check_question: bool = Field(description="이해 확인 질문 포함 여부")


JUDGE_SYSTEM = """너는 교육 콘텐츠 품질 평가자다.
주어진 교사(teacher) 응답이 다음 기준을 만족하는지 평가한다:
1. 일상 비유나 구체 예시가 포함되어 있는가
2. 학습자가 스스로 점검할 수 있는 질문이 있는가
3. 한국어로 명확하게 작성되었는가
1~5점 척도로 평가하고 JSON으로 반환한다.
"""


def _ask_teacher(question: str) -> str:
    agent = build_teacher_agent()
    result = agent.invoke({"messages": [HumanMessage(content=question)]})
    ai = next(
        (
            m
            for m in reversed(result["messages"])
            if isinstance(m, AIMessage) and (m.content or "").strip()
        ),
        None,
    )
    assert ai is not None, "teacher_agent 가 응답을 만들지 못함"
    return ai.content


def _judge(teacher_answer: str) -> JudgeVerdict:
    judge = get_llm(temperature=0.0).with_structured_output(JudgeVerdict)
    verdict: JudgeVerdict = judge.invoke(  # type: ignore[assignment]
        [
            SystemMessage(content=JUDGE_SYSTEM),
            HumanMessage(content=f"평가 대상 응답:\n\n{teacher_answer}"),
        ]
    )
    return verdict


@pytest.mark.parametrize(
    "question",
    [
        "역전파 알고리즘을 쉽게 설명해줘",
        "왜 트랜지스터가 컴퓨터의 핵심인지 알려줘",
    ],
)
def test_teacher_response_is_pedagogically_sound(question: str) -> None:
    answer = _ask_teacher(question)
    verdict = _judge(answer)

    assert verdict.score >= 3, f"낮은 평가: {verdict.score} / 이유: {verdict.reason}"
    assert verdict.has_analogy, "비유/예시가 누락됨"
    assert verdict.has_check_question, "확인 질문이 누락됨"
