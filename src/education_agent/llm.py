"""LLM 인스턴스 팩토리."""

from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()


@lru_cache(maxsize=4)
def get_llm(model: str = "gpt-4o-mini", temperature: float = 0.3) -> ChatOpenAI:
    """OpenAI Chat 모델 인스턴스를 반환한다.

    환경 변수 ``OPENAI_API_KEY`` 필요.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY 환경변수가 설정되지 않았습니다. .env 파일을 확인하세요."
        )
    return ChatOpenAI(model=model, temperature=temperature, api_key=api_key)
