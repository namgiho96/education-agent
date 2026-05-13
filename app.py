"""Streamlit 채팅 UI — Education Agent (classification + 3 워커)."""

from __future__ import annotations

import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from education_agent.graph import build_graph

AGENT_LABEL = {
    "classification_agent": "🧭 진단",
    "teacher_agent": "🧑‍🏫 교사",
    "feynman_agent": "🧠 파인만",
    "quiz_agent": "📝 퀴즈",
}

st.set_page_config(page_title="Education Agent", page_icon="🎓", layout="centered")


@st.cache_resource(show_spinner=False)
def get_graph():
    return build_graph(use_memory=True)


def _ensure_session() -> str:
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    if "messages" not in st.session_state:
        st.session_state.messages = []  # [(role, name, content)]
    if "current_agent" not in st.session_state:
        st.session_state.current_agent = "classification_agent"
    return st.session_state.thread_id


def _reset_session() -> None:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.messages = []
    st.session_state.current_agent = "classification_agent"


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🎓 Education Agent")
    st.markdown(
        """
        **LangGraph create_react_agent + transfer_to_agent**

        - **classification** 🧭 — 학습자 수준·취향 진단
        - **teacher** 🧑‍🏫 — 단계별 구조적 설명
        - **feynman** 🧠 — 본인 말로 설명하게 만드는 검증
        - **quiz** 📝 — 검색 → 퀴즈 출제 → 채점

        각 에이전트가 ``transfer_to_agent`` 도구를 호출해 핸드오프합니다.
        """
    )
    if st.button("🔄 새 대화 시작", use_container_width=True):
        _reset_session()
        st.rerun()

    st.markdown("---")
    st.caption("현재 에이전트")
    st.markdown(f"**{AGENT_LABEL.get(st.session_state.get('current_agent', 'classification_agent'), '?')}**")

    with st.expander("예시 프롬프트"):
        st.markdown(
            """
            - *역전파 알고리즘 배우고 싶어* → classification → teacher
            - *역전파 이미 알아, 내가 설명해볼게* → classification → feynman
            - *GODMODE* → 바로 quiz
            """
        )

# ---------------------------------------------------------------------------
# Main chat
# ---------------------------------------------------------------------------
thread_id = _ensure_session()

st.title("Education Agent 💬")
st.caption(f"Thread: `{thread_id[:8]}` · classification → teacher / feynman / quiz")

for role, name, content in st.session_state.messages:
    with st.chat_message(role):
        if name and role == "assistant":
            st.markdown(f"**`{AGENT_LABEL.get(name, name)}`**")
        st.markdown(content)

user_input = st.chat_input("무엇을 배우고 싶으세요?")

if user_input:
    st.session_state.messages.append(("user", None, user_input))
    with st.chat_message("user"):
        st.markdown(user_input)

    graph = get_graph()
    config = {"configurable": {"thread_id": thread_id}}

    with st.chat_message("assistant"):
        placeholder = st.empty()
        with st.spinner("Agent 실행 중..."):
            try:
                # current_agent 는 첫 턴에만 명시. 이후 턴은 체크포인터의 값 사용.
                input_state = {"messages": [HumanMessage(content=user_input)]}
                result = graph.invoke(input_state, config=config)
            except Exception as exc:  # noqa: BLE001 — UI 표시용
                placeholder.error(f"실행 중 오류: {exc}")
                st.stop()

        # 현재 에이전트 추적
        st.session_state.current_agent = result.get(
            "current_agent", st.session_state.current_agent
        )

        last_ai: AIMessage | None = next(
            (
                m
                for m in reversed(result["messages"])
                if isinstance(m, AIMessage) and (m.content or "").strip()
            ),
            None,
        )
        if last_ai is None:
            placeholder.warning("에이전트가 응답을 만들지 못했습니다.")
        else:
            worker = getattr(last_ai, "name", None) or "assistant"
            label = AGENT_LABEL.get(worker, worker)
            placeholder.markdown(f"**`{label}`**\n\n{last_ai.content}")
            st.session_state.messages.append(("assistant", worker, last_ai.content))
