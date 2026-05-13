"""도구 단위 테스트 — transfer_to_agent / generate_quiz / web_search_tool."""

from __future__ import annotations

import pytest
from langgraph.types import Command

from education_agent.tools import quiz_tools, shared_tools
from education_agent.tools.quiz_tools import Question, Quiz


# ---------------------------------------------------------------------------
# transfer_to_agent — Command 반환 검증
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "target", ["teacher_agent", "feynman_agent", "quiz_agent", "classification_agent"]
)
def test_transfer_to_agent_returns_parent_command(target: str) -> None:
    cmd = shared_tools.transfer_to_agent.invoke({"agent_name": target})

    assert isinstance(cmd, Command)
    assert cmd.goto == target
    assert cmd.graph == Command.PARENT
    assert cmd.update == {"current_agent": target}


# ---------------------------------------------------------------------------
# generate_quiz — LLM 모킹으로 구조화 출력 검증
# ---------------------------------------------------------------------------


class _FakeStructuredLLM:
    """``with_structured_output(Quiz)`` 가 호출되면 자기 자신을 돌려주고,
    ``invoke`` 호출 시 미리 정해둔 Quiz 인스턴스를 반환하는 가짜 LLM."""

    def __init__(self, quiz: Quiz) -> None:
        self.quiz = quiz
        self.last_prompt: str | None = None

    def with_structured_output(self, schema):  # noqa: D401, ARG002
        return self

    def invoke(self, prompt: str):
        self.last_prompt = prompt
        return self.quiz


def _sample_quiz() -> Quiz:
    return Quiz(
        topic="역전파",
        questions=[
            Question(
                question="역전파의 핵심 아이디어는?",
                options=[
                    "A. 손실에 대한 기울기를 chain rule 로 전파",
                    "B. 신경망을 더 깊게 쌓는다",
                    "C. 가중치를 무작위로 바꾼다",
                    "D. 학습률을 자동 조정한다",
                ],
                correct_answer="A. 손실에 대한 기울기를 chain rule 로 전파",
                explanation="역전파는 출력 손실의 기울기를 chain rule 로 거꾸로 전파해 가중치를 업데이트한다.",
            )
        ],
    )


def test_generate_quiz_returns_structured_quiz(monkeypatch) -> None:
    fake = _FakeStructuredLLM(quiz=_sample_quiz())
    monkeypatch.setattr(quiz_tools, "get_llm", lambda **kw: fake)

    result = quiz_tools.generate_quiz.invoke(
        {
            "research_text": "역전파(backpropagation)는 신경망 학습 알고리즘이다.",
            "topic": "역전파",
            "difficulty": "easy",
            "num_questions": 1,
        }
    )

    assert isinstance(result, Quiz)
    assert result.topic == "역전파"
    assert len(result.questions) == 1
    assert result.questions[0].correct_answer in result.questions[0].options
    # 프롬프트가 research_text 와 topic 을 포함해야 함
    assert "역전파" in fake.last_prompt
    assert "easy" in fake.last_prompt


# ---------------------------------------------------------------------------
# web_search_tool — 네트워크 호출 모킹
# ---------------------------------------------------------------------------


class _FakeDDGS:
    def __init__(self, results: list[dict]) -> None:
        self._results = results

    def __enter__(self):
        return self

    def __exit__(self, *exc):  # noqa: D401, ARG002
        return False

    def text(self, query: str, max_results: int = 5):  # noqa: ARG002
        return iter(self._results)


def test_web_search_tool_normalizes_results(monkeypatch) -> None:
    fake_results = [
        {"title": "Backprop", "href": "https://example.com/bp", "body": "역전파 설명..."},
        {"title": "Chain rule", "href": "https://example.com/cr", "body": "연쇄법칙..."},
    ]
    monkeypatch.setattr(shared_tools, "DDGS", lambda: _FakeDDGS(fake_results))

    out = shared_tools.web_search_tool.invoke({"query": "역전파 알고리즘"})

    assert isinstance(out, list)
    assert out[0] == {
        "title": "Backprop",
        "url": "https://example.com/bp",
        "snippet": "역전파 설명...",
    }


def test_web_search_tool_handles_empty(monkeypatch) -> None:
    monkeypatch.setattr(shared_tools, "DDGS", lambda: _FakeDDGS([]))

    out = shared_tools.web_search_tool.invoke({"query": "asdfqwer1234"})

    assert isinstance(out, str)
    assert "결과가 없습니다" in out


def test_web_search_tool_handles_exception(monkeypatch) -> None:
    class _Broken:
        def __enter__(self):
            raise RuntimeError("network down")

        def __exit__(self, *exc):  # noqa: D401, ARG002
            return False

    monkeypatch.setattr(shared_tools, "DDGS", lambda: _Broken())

    out = shared_tools.web_search_tool.invoke({"query": "x"})

    assert isinstance(out, str)
    assert "오류" in out
