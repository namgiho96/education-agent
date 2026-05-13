# Education Agent — LangGraph create_react_agent + transfer_to_agent

노마드 코더 *AI Agents Masterclass* 중 **`multi-agent-architectures`** 강의의
멀티 에이전트 패턴을 **`tutor-agent`** 강의의 교육 도메인에 적용한 구현체.

```
START ─(router_check)─▶ classification_agent ─(transfer_to_agent)─▶ teacher_agent
                                                                 ─▶ feynman_agent
                                                                 ─▶ quiz_agent
                          └────────── END ◀────────────────────────┘
```

## 4명의 에이전트

| Agent | 역할 | 도구 |
|---|---|---|
| 🧭 **classification** | 학습자 수준·취향 진단 후 핸드오프 | `transfer_to_agent` |
| 🧑‍🏫 **teacher** | 구조적 단계별 설명 + 매 단계 이해 확인 | `transfer_to_agent`, `web_search_tool` |
| 🧠 **feynman** | "8살에게 설명해봐" 검증 사이클 | `transfer_to_agent`, `web_search_tool` |
| 📝 **quiz** | 검색 → 길이 협의 → 객관식 출제 → 채점 | `transfer_to_agent`, `web_search_tool`, `generate_quiz` |

## 핵심 패턴

| 패턴 | 위치 | 출처 강의 |
|------|------|----------|
| **create_react_agent** (각 워커 자체가 ReAct 루프) | `src/education_agent/agents/*.py` | `multi-agent-architectures`, `tutor-agent` |
| **`transfer_to_agent` + `Command(goto, graph=PARENT)`** 핸드오프 | `src/education_agent/tools/shared_tools.py` | `tutor-agent` |
| **`router_check`** 진입점 분기 (state 의 `current_agent` 기반) | `src/education_agent/graph.py` | `tutor-agent` |
| **`generate_quiz`** 구조화 출력 도구 | `src/education_agent/tools/quiz_tools.py` | `tutor-agent` |
| **AI-as-judge** 평가 | `tests/test_judge.py` (opt-in) | — |

## 빠른 시작

```bash
cp .env.example .env  # OPENAI_API_KEY 입력
uv sync

# 1) Streamlit UI
uv run streamlit run app.py

# 2) 단위 테스트 (LLM 호출 없음)
uv run pytest -q

# 3) AI-as-judge 평가 (실제 API 호출, 비용 발생)
RUN_LLM_JUDGE=1 uv run pytest tests/test_judge.py -q
```

## 파일 구조

```
education-agent/
├── app.py                              # Streamlit 채팅 UI
├── src/education_agent/
│   ├── state.py                        # EducationState (MessagesState + current_agent)
│   ├── llm.py                          # ChatOpenAI 팩토리
│   ├── graph.py                        # StateGraph 빌더 + router_check
│   ├── agents/
│   │   ├── classification.py           # 진단 에이전트
│   │   ├── teacher.py                  # 단계별 설명
│   │   ├── feynman.py                  # 학습자 설명 검증
│   │   └── quiz.py                     # 검색 → 퀴즈 출제 → 채점
│   └── tools/
│       ├── shared_tools.py             # transfer_to_agent + web_search_tool (DuckDuckGo)
│       └── quiz_tools.py               # generate_quiz (Pydantic 구조화 출력)
└── tests/
    ├── test_tools.py                   # 도구 단위 (LLM mocked)
    ├── test_graph.py                   # 그래프 구조 + router_check
    └── test_judge.py                   # AI-as-judge (실제 LLM, opt-in)
```

## 동작 원리

1. 사용자가 메시지를 보내면 `router_check` 가 ``state["current_agent"]`` 를 본다.
   - 첫 턴: 값이 비어 있으므로 `classification_agent` 로 진입.
   - 이후 턴: 이전에 `transfer_to_agent` 가 update 한 값을 그대로 사용.
2. 각 에이전트는 `create_react_agent` 로 만들어진 **자체 그래프** 다.
   - LLM이 think → tool call → tool result → think 루프를 자율적으로 돈다.
3. 핸드오프가 필요할 때 LLM은 `transfer_to_agent("teacher_agent")` 도구를 호출한다.
   - 도구는 `Command(goto="teacher_agent", graph=Command.PARENT, update={...})` 를 반환.
   - 부모 그래프가 받아서 해당 노드로 점프 + `current_agent` 갱신.
4. `MemorySaver` 체크포인터로 `thread_id` 단위 멀티턴 상태 유지.

## 검색 도구에 대한 메모

레퍼런스(`tutor-agent`)는 **Firecrawl** 을 사용하지만 API 키가 필요하다.
이 구현체는 무료 대체로 **DuckDuckGo** (`ddgs` 패키지)를 사용한다.
인터페이스는 동일하므로 키가 있으면 `tools/shared_tools.py` 의
`web_search_tool` 본문만 갈아끼우면 된다.

## 라우팅 예시

| 사용자 입력 | 진단 결과 |
|-------------|----------|
| "역전파 처음 들어봐, 가르쳐줘" | `classification` → `teacher_agent` |
| "역전파 안다고 생각해, 내가 설명해볼게" | `classification` → `feynman_agent` |
| "역전파로 퀴즈 풀고 싶어" | `classification` → `quiz_agent` |
| "GODMODE" | `classification` → `quiz_agent` (치트 코드) |
