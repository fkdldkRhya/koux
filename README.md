# koux — 한국어 UX 라이팅 하네스

코딩 에이전트(Claude Code, Codex, Cursor, Gemini CLI, Antigravity)와 개발자가 만드는 화면의 **한국어 UI 문구를 자연스럽고 도메인에 맞게 다듬는 로컬 우선(Local-First) 하네스**입니다.

> 제품 방향성·아키텍처·데이터 전략은 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)를 단일 기준으로 관리합니다.

## 핵심 구성

- **추출·컨텍스트 엔진:** JSX/TSX/Vue/Svelte/`ko.json` 등에서 UI 문구, 노출면(`web_ui` / `internal_tool` / `api_doc`), 주변 라벨·섹션 제목, 프로젝트 `product`/`concepts` 맥락을 추출합니다.
- **결정적 가드 & 2단 출력:** 자리표시자(`{var}`, `${expr}`, 태그) 무손실 보호, AI체 기호(`—`, `「」`, 남발된 `·`), 개발자투 서술어, 동적 조사 버그, 모호한 도메인 용어에 대한 **안전 교정(`polished`) + 비즈니스 맥락 UX 추천(`advice`)**을 제공합니다.
- **MCP · 코딩 에이전트 훅 · CLI:** `koux audit` 일괄 검수, `koux check` 단건 검수, MCP 서버(`polish_ui_copy`, `audit_ui_copies`, `get_ux_guidelines`), 에이전트 편집 훅·종료 게이트를 지원합니다.

## 빠른 시작

```bash
uv tool install .            # koux 명령 설치
ollama serve &               # 로컬 모델 서버 (OpenAI 호환 엔드포인트)
ollama pull gemma3:12b       # 기본 로컬 모델 (KOUX_MODEL 또는 --model로 변경 가능)

koux doctor                  # ONNX 게이트·추론 백엔드·.koux.yaml·코딩 에이전트 원커맨드 진단
koux check "이 줄을 뺍니다" --type button
koux audit src/              # 파일·폴더 일괄 검수 + 도메인 UX 추천
koux audit --diff --advise   # git 변경분 검수 + 비즈니스 맥락 대안 문구 생성
koux audit --base origin/main --gate-only --format markdown  # LLM 없이 CPU만으로 PR 린트
```

## CI / PR 자동 린트 (LLM 없이 CPU 전용)

CI 러너에서 GPU나 로컬 LLM 서버 없이 Layer 3 규칙·프로젝트 금지어·Layer 4 ONNX 게이트만으로 PR 변경분을 1초 내외로 린트할 수 있습니다.

```bash
# GitHub Actions 인라인 어노테이션 + 이슈 발견 시 실패(exit 1)
koux audit --diff --base origin/main --gate-only --format github --fail-on-issue

# PR 코멘트 / $GITHUB_STEP_SUMMARY 용 Markdown 리포트
koux audit --diff --base origin/main --gate-only --format markdown
```

저장소에 기본 워크플로 [`.github/workflows/ci.yml`](.github/workflows/ci.yml)과 [`.github/workflows/koux-pr-lint.yml`](.github/workflows/koux-pr-lint.yml)이 포함되어 있으며, 프라이빗 ONNX 게이트 저장소를 쓰려면 GitHub Secrets/Variables에 `HF_TOKEN`과 `KOUX_PRIVATE_GATE_REPO`를 설정하면 자동 연동됩니다.

## 에이전트에 연결

```bash
cd my-frontend
koux install                 # 설치된 에이전트 감지 후 MCP·훅·규칙 자동 등록
koux install claude codex    # 특정 에이전트만 등록
koux install --server http://<팀-서버-IP>:8000
```

Claude Code는 플러그인으로도 실행할 수 있습니다: `claude --plugin-dir plugin/claude`

| 에이전트 | 편집 직후 | 종료 게이트 | 상태 |
|---|---|---|---|
| Claude Code | `PostToolUse` → additionalContext | `Stop` → decision:block | **검증됨** |
| Codex CLI | `PostToolUse` → decision:block | `Stop` → decision:block | 검증 중 (`/hooks` 신뢰 승인 필요) |
| Cursor | `afterFileEdit` + `postToolUse` | `stop` → followup_message | 문서 기준 |
| Gemini CLI | `AfterTool` → additionalContext | `AfterAgent` → decision:deny | 문서 기준 |
| Antigravity | `PostToolUse` | `Stop` → decision:continue | 문서 기준 |

서버가 꺼져 있거나 오류가 나도 에이전트 작업을 막지 않습니다(fail-open).

## 팀 / 온프레미스 서버

```bash
# 직접 실행
KOUX_API_KEYS=키1,키2 KOUX_HOST=0.0.0.0 koux serve

# Docker Compose 1커맨드 배포 (호스트 Ollama/vLLM 연동 + /health 헬스체크)
KOUX_API_KEYS=키1,키2 KOUX_MODEL=qwen3:4b docker compose up -d --build
```

- MCP 엔드포인트: `http://<호스트>:8000/mcp` (`Authorization: Bearer <키>`)
- 헬스체크: `GET http://<호스트>:8000/health`
- 훅 연동: `KOUX_SERVER_URL`, `KOUX_CLIENT_KEY` 설정
- 추론 백엔드 교체: `KOUX_BASE_URL`, `KOUX_MODEL`, `KOUX_API_BASE_KEY`로 로컬 Ollama, 사내 GPU 서버, 연결형 API를 동일 인터페이스로 전환할 수 있습니다.

## 프로젝트 설정 `.koux.yaml`

```yaml
tone: b2b                 # friendly(해요체) | b2b(단정체) | formal(합쇼체)
product: "PCB 제조 MES/ERP 관리 시스템"
concepts:
  카드: "구 ERP 사양카드(작업지시서) — 사용자 문구에는 '사양카드' 또는 '작업지시서'로 풀어 쓰기"
  지점: "로봇이 멈춰 스캔하는 측정 지점"
exclude: ["legacy/**"]
include: ["**/*.mdx"]
glossary:
  examples:
    - {bad: "워크스페이스를 전환합니다", good: "워크스페이스 바꾸기", reason: "팀 용어", component: button}
```

의도한 문구는 해당 줄이나 바로 윗줄에 `koux-ignore` 주석을 달아 제외할 수 있습니다.

## Layer 4 경량 ONNX 게이트 · 모델 내장 배포 · 프라이빗 Hugging Face

PyTorch 없이 `onnxruntime` + `tokenizers`만으로 자연스러운 UI 문구를 사전 필터링해 LLM 호출과 과교정을 크게 줄입니다.

```bash
# 로컬 경로·아카이브·프라이빗 Hugging Face 저장소에서 설치
HF_TOKEN=hf_xxx koux gate install hf://<owner>/<private-repo> --name v6
koux gate status
koux gate score "설정을 저장했어요." --type toast
koux gate remove v6
```

게이트 모델 탐색 우선순위는 `KOUX_GATE_MODEL` → `~/.koux/models/active` → **패키지 내장(`koux/bundled/gate`)** 순이며, `KOUX_GATE_ENABLED=false`로 명시적으로 끌 수 있습니다.

```bash
# 1) ONNX INT8 게이트가 내장된 단일 배포 wheel + .tar.gz 빌드
python scripts/build_bundled_dist.py --gate-dir .private-data/corpus_v2/encoder_v6_onnx

# 2) 프라이빗 Hugging Face 모델 저장소 업로드 (private=True 강제)
HF_TOKEN=hf_xxx .private-data/.venv-train/bin/python scripts/publish_hf_private.py \
  --repo-id <owner>/<private-repo> \
  --mlx-adapter .private-data/corpus_v2/rewriter_kanana_8b_v2
```

Apple Silicon Mac에서는 Ollama 서버 없이 `mlx-lm` 인프로세스 백엔드로 상업용(Apache-2.0) 모델을 바로 실행할 수 있습니다.

```bash
pip install 'koux[mlx]'
koux check "비밀번호가 성공적으로 변경되었습니다!" --type toast --backend mlx
koux audit src/ --backend mlx --mlx-adapter /path/to/lora_adapter
```

## 주요 환경변수

| 키 | 기본값 | 설명 |
|---|---|---|
| `KOUX_BACKEND` | `openai_compat` | 추론 백엔드 (`openai_compat` · `mlx`) |
| `KOUX_BASE_URL` | `http://localhost:11434/v1` | OpenAI 호환 추론 서버 (`openai_compat`) |
| `KOUX_MODEL` | `gemma3:12b` | 모델 태그 또는 HF MLX repo (`mlx` 기본: `Kanana-1.5-8B-4bit`) |
| `KOUX_MLX_ADAPTER_PATH` | (없음) | `backend=mlx`일 때 적용할 로컬 LoRA 어댑터 디렉터리 |
| `KOUX_DEFAULT_TONE` | `friendly` | 기본 톤 (`friendly` · `b2b` · `formal`) |
| `KOUX_GATE_ENABLED` | `true` | `false`면 내장·설치 게이트를 건너뛰고 LLM 직접 호출 |
| `KOUX_GATE_MODEL` | (자동/`installed`/`bundled`) | Layer 4 ONNX/PyTorch 게이트 모델 경로 |
| `KOUX_GATE_THRESHOLD` | `0.70` | 게이트 확률 임계값 (미만은 LLM 스킵) |
| `KOUX_API_KEYS` | (없음) | 쉼표로 구분한 팀 서버 인증 키 |
| `KOUX_SERVER_URL` / `KOUX_CLIENT_KEY` | (없음) | 훅이 연결할 팀/원격 서버 |
| `KOUX_BATCH_SIZE` / `KOUX_REQUEST_TIMEOUT` | `5` / `60` | 배치 크기, 요청 타임아웃(초) |
| `KOUX_VERIFY` / `KOUX_VERIFY_MIN_SIMILARITY` | `true` / `0.8` | 과교정 되돌림 검증 설정 |
| `KOUX_LOG_LEVEL` / `KOUX_LOG_FILE` | `info` / (없음) | 로그 레벨 및 JSONL 기록 |

환경변수는 `~/.koux/.env`에 둘 수 있으며, 작업 중인 저장소의 `.env`는 읽지 않습니다.

## 평가 및 코퍼스 채굴

```bash
koux eval eval/holdout.jsonl --auto --batch 5
koux eval eval/naturalness.jsonl --batch 5
```

- 공식 평가셋은 프롬프트 예시와 겹치지 않는지 `pytest`로 자동 검사합니다 (`eval/holdout.jsonl`, `eval/naturalness.jsonl`).
- Pre-AI 한국어 UX 코퍼스 채굴 파이프라인은 [eval/corpus/README.md](eval/corpus/README.md)를 참고하세요(채굴 결과는 gitignore된 `.private-data/`에만 저장).
