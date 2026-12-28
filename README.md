# 간단한 LangChain 프로젝트 빌드 템플릿

uv로 환경을 만들고, LangChain과 LangGraph 예제를 주피터 노트북에서 셀 단위로 실행해 보는 템플릿입니다.

#### 목차

- [빠른 시작](#빠른-시작)
- [디렉토리 구조](#디렉토리-구조)
- [1. uv 가상환경 구축](#1-uv-가상환경-구축)
- [2. `.gitignore` 선언 및 프로젝트 빌드](#2-gitignore-선언-및-프로젝트-빌드)
- [3. LangChain, LangGraph 예제 노트북](#3-langchain-langgraph-예제-노트북)
- [문제 해결](#문제-해결)

## 빠른 시작

[uv](https://docs.astral.sh/uv/getting-started/installation/)가 설치돼 있어야 합니다. 명령은 모두 프로젝트 루트에서 실행합니다.

```powershell
# 1. Python 3.15와 패키지를 한 번에 설치 (.venv 생성)
uv sync

# 2. .env가 없을 때만: 예시를 복사하고 OPENAI_API_KEY 값을 채우기
Copy-Item .env.example .env

# 3. JupyterLab 실행
uv run jupyter lab
```

VS Code에서는 노트북을 열고 오른쪽 위 **커널 선택 → Python 환경 → `.venv`** 를 고른 뒤 `Shift+Enter`로 셀을 실행합니다.

API 키 없이 먼저 확인하려면 LangGraph 노트북부터 실행하세요. OpenAI를 호출하지 않습니다.

## 디렉토리 구조

```text
langChain_template/
├── README.md
├── pyproject.toml              # 프로젝트 정보와 의존성
├── uv.lock                     # 설치 버전 고정 (커밋 대상)
├── .python-version             # 3.15
├── .gitignore
├── .env                        # OPENAI_API_KEY (커밋 금지)
├── .env.example                # .env 작성 예시
├── langchain_examples/         # OpenAI API 키 필요
│   ├── 01_basic_call/
│   │   └── basic_call.ipynb
│   ├── 02_tool_call/
│   │   └── tool_call.ipynb
│   └── 03_rag/
│       ├── rag.ipynb
│       └── data/               # RAG용 샘플 문서
└── langgraph_examples/         # API 키 불필요
    ├── 01_simple_workflow/
    │   └── simple_workflow.ipynb
    └── 02_branch_loop/
        └── branch_loop.ipynb
```

**구조 가이드라인**

- 예제 하나가 디렉토리 하나입니다. 서로 import하지 않으므로 필요한 폴더만 복사해 써도 됩니다.
- 새 예제는 `NN_이름/이름.ipynb` 형식으로 추가하고, 필요한 데이터는 그 폴더의 `data/`에 둡니다.
- 폴더나 파일 이름을 `langchain`, `langgraph`, `openai`로 짓지 마세요. 설치된 패키지 대신 그 폴더가 import될 수 있습니다.
- 키는 코드에 적지 않고 `.env`에 둡니다. 노트북은 `load_dotenv()`로 상위 폴더의 `.env`를 찾아 읽습니다.

## 1. uv 가상환경 구축

### uv 필수 사용법

| 하고 싶은 일 | 명령 |
| --- | --- |
| 환경을 잠금 파일과 똑같이 맞추기 | `uv sync` |
| 패키지 추가 / 제거 | `uv add <패키지>` / `uv remove <패키지>` |
| 개발용 패키지 추가 | `uv add --dev <패키지>` |
| 가상환경에서 명령 실행 | `uv run <명령>` |
| 패키지 하나만 업그레이드 | `uv lock --upgrade-package <패키지>` 후 `uv sync` |
| 전체 업그레이드 | `uv lock --upgrade` 후 `uv sync` |
| 의존성 트리 보기 | `uv tree` |
| Python 설치 / 버전 고정 | `uv python install 3.15` / `uv python pin 3.15` |

- `uv run`을 쓰면 가상환경을 활성화하지 않아도 됩니다. 직접 활성화하려면 PowerShell에서 `.venv\Scripts\Activate.ps1`을 실행합니다.
- `uv pip install`로 설치한 패키지는 `pyproject.toml`에 기록되지 않습니다. `uv add`를 쓰세요.

### 설치된 패키지

| 구분 | 패키지 |
| --- | --- |
| LLM | `langchain`, `langchain-openai`, `langchain-text-splitters`, `langgraph`, `numpy`(벡터 검색용) |
| 웹 / 설정 | `fastapi[standard]`(uvicorn 포함), `python-dotenv` |
| 개발용 | `jupyterlab`, `ipykernel`, `ruff` |

### 처음부터 직접 만든다면

```powershell
uv init --bare --python 3.15
uv python pin 3.15
uv add langchain langchain-openai langchain-text-splitters langgraph numpy "fastapi[standard]" python-dotenv
uv add --dev jupyterlab ipykernel ruff
```

## 2. `.gitignore` 선언 및 프로젝트 빌드

`.gitignore`는 [github/gitignore](https://github.com/github/gitignore)의 Python, Windows, macOS, VisualStudioCode, JetBrains 템플릿에서 필요한 항목만 골라 용도별로 정리했습니다. 직접 더한 항목에는 `[추가]` 주석이 있습니다.

| 커밋하지 않음 | 커밋함 |
| --- | --- |
| `.env`, `.env.*`, `*.pem`, `*.key` | `.env.example` |
| `.venv` | `pyproject.toml`, `uv.lock`, `.python-version` |
| `__pycache__/`, `.ipynb_checkpoints`, `.ruff_cache/` | `*.ipynb` |
| `*.sqlite`, `chroma_db/`, `faiss_index/`, `.langgraph_api/` | `.vscode/settings.json` 등 공유 설정 |

자주 쓰는 확인 명령:

```powershell
git init                          # 아직 Git 저장소가 아닐 때
git check-ignore -v .env          # 어떤 규칙으로 무시되는지 확인
git status --ignored              # 무시된 파일까지 보기
git rm --cached <파일>            # 이미 커밋한 파일을 추적에서만 제외
```

키가 한 번이라도 커밋됐다면 파일을 지워도 기록에 남습니다. OpenAI에서 키를 폐기하고 새로 발급하세요.

이 프로젝트는 배포용 패키지가 아니므로 `uv sync`가 빌드 단계입니다. 코드 정리는 다음 명령으로 합니다.

```powershell
uv run ruff check .
uv run ruff format .
```

## 3. LangChain, LangGraph 예제 노트북

번호 순서대로 보는 것을 권합니다. 각 노트북은 위에서 아래로 실행하고, 끝에 레시피 요약표가 있습니다.

| 노트북 | 내용 | API 키 |
| --- | --- | --- |
| [간단한 호출 및 사용](langchain_examples/01_basic_call/basic_call.ipynb) | 호출, 스트리밍, 프롬프트 체인, 구조화 출력, 배치, 멀티턴 | 필요 |
| [간단한 tool call](langchain_examples/02_tool_call/tool_call.ipynb) | 도구 정의, 직접 실행 루프, `create_agent`, 오류 처리 | 필요 |
| [간단한 RAG 시스템](langchain_examples/03_rag/rag.ipynb) | 문서 로드, 분할, 임베딩, 검색, 출처가 있는 답변 | 필요 |
| [간단한 워크플로우](langgraph_examples/01_simple_workflow/simple_workflow.ipynb) | State, Node, Edge, 스트리밍, reducer | 불필요 |
| [분기와 루프](langgraph_examples/02_branch_loop/branch_loop.ipynb) | 조건 분기, 반복과 종료 조건, `recursion_limit`, `Command` | 불필요 |

- LangGraph 예제는 LangChain 없이 순수 Python 함수로만 구성했습니다.
- LangChain 예제를 실행하면 OpenAI 사용 요금이 발생합니다. 모델은 각 노트북 0번(준비, 설정) 섹션의 `MODEL`에서 바꿉니다.

## 문제 해결

| 증상 | 해결 |
| --- | --- |
| `ModuleNotFoundError` | 커널이 `.venv`인지 확인하고 `uv sync` 실행 |
| `OPENAI_API_KEY`가 없다는 오류 | 프로젝트 루트의 `.env`를 확인하고 커널 재시작 |
| 키를 바꿨는데 예전 키가 쓰임 | 커널 재시작. 시스템 환경 변수에 같은 이름이 있으면 그 값이 우선하므로 `load_dotenv(override=True)` 사용 |
| `APIConnectionError`, 시간 초과 | 네트워크에서 `api.openai.com`이 차단됐는지 확인: `curl.exe -m 10 https://api.openai.com/v1/models` (401 응답이면 연결은 정상) |
| 모델을 찾을 수 없다는 오류 | 계정에서 쓸 수 있는 모델 이름으로 `MODEL` 변경 |
| RAG에서 `data` 폴더를 못 찾음 | 노트북 작업 폴더가 `langchain_examples/03_rag`인지 확인 |
