# koux — 한국어 UX 라이팅 하네스

코딩 에이전트(Claude Code, Codex, Cursor, Gemini CLI, Antigravity)가 만든 화면의 **한국어 UI 카피를 자연스럽게 다듬도록 강제**하는 도구입니다.

- **엔진:** 로컬 sLM(기본 Ollama `gemma3:12b`)을 감싸고 윤문 전 과정을 통제합니다. 순서는 입력 정리 → 프롬프트 조립 → 호출 → 파싱 → 검증 → 자가 수정 → 폴백 → 기록입니다.
- **MCP 서버:** `polish_ui_copy`, `audit_ui_copies`, `get_ux_guidelines` 세 가지 툴을 제공합니다. stdio(개인)와 streamable-http(팀 공유) 모드를 지원합니다.
- **강제 장치(훅):** 파일을 고치면 검수를 백그라운드에서 돌립니다. 결과는 다음 편집 때 에이전트에게 전달하고, 고치지 않은 문구가 남아 있으면 작업 종료를 막습니다. 셸로 고친 파일도 종료할 때 git 변경분을 훑어서 잡아냅니다.

## 설치

```bash
uv tool install .            # koux 명령 설치
ollama serve &               # 모델 서버
ollama pull gemma3:12b       # 기본 모델. 다른 모델은 KOUX_MODEL 또는 --model로 지정
koux check "이 줄을 뺍니다" --type button
```

### 모델 고르기

모델은 `KOUX_MODEL` 환경변수(또는 `~/.koux/.env`)로 정하고, 명령마다 `--model`로 바꿀 수도 있습니다. 지정한 모델을 아직 받지 않았다면 서버 배너에 `ollama pull` 안내가 나옵니다.

```bash
KOUX_MODEL=gemma4:26b-a4b koux serve       # 운영 서버 후보 (MoE: 26B 중 4B만 계산해 빠름, 메모리 16GB+)
koux eval eval/evalset.jsonl --model gemma4:12b
```

| 모델 | 상태 |
|---|---|
| `gemma3:12b` | 기본값. 과교정 25%(목표 10%), 문구당 3.1초(M5 24GB, 배치 5) |
| `gemma4:26b-a4b` | 운영 서버 후보. 서버에서 `koux eval`로 확인 예정 |
| `gemma4:12b` | 대안 |
| `gemma3:4b` | 비권장. 과교정 23.5%, 변수 누락 발생 |

## 에이전트에 붙이기

```bash
cd my-frontend
koux install                 # 설치된 에이전트를 감지해서 전부 설정
koux install claude codex    # 특정 에이전트만
koux install --server http://192.168.0.12:8000   # 팀 서버 사용
```

Claude Code는 플러그인으로도 설치할 수 있습니다: `claude --plugin-dir plugin/claude`

| 에이전트 | 편집 직후 | 종료 게이트 | 상태 |
|---|---|---|---|
| Claude Code | `PostToolUse` → additionalContext | `Stop` → decision:block | **검증됨** (실제 페이로드) |
| Codex CLI | `PostToolUse` → decision:block | `Stop` → decision:block | 검증 중 (`/hooks`에서 신뢰 승인 필요) |
| Cursor | `afterFileEdit` + `postToolUse` → additional_context | `stop` → followup_message | 미검증 (문서 기준) |
| Gemini CLI | `AfterTool` → additionalContext | `AfterAgent` → decision:deny | 미검증 (문서 기준) |
| Antigravity | `PostToolUse` (검수 시작만) | `Stop` → decision:continue | 미검증 (문서 기준) |

모든 에이전트는 종료 시 **git 변경분 스캔**으로 훅을 거치지 않은 편집까지 잡습니다. koux 서버가 꺼져 있거나 오류가 나도 에이전트 작업은 막지 않고 통과시킵니다(fail-open).

## 팀 서버 (맥 미니)

```bash
KOUX_API_KEYS=키1,키2 KOUX_HOST=0.0.0.0 koux serve
```

IDE에서는 MCP URL `http://<맥미니-IP>:8000/mcp`에 `Authorization: Bearer <키>` 헤더를 붙여 연결합니다. 훅이 팀 서버를 쓰게 하려면 `KOUX_SERVER_URL`과 `KOUX_CLIENT_KEY`를 설정하세요.

## CLI로 바로 검수하기

```bash
koux check "이 줄을 뺍니다" --type button
koux audit src/                          # 파일·폴더 일괄 검수 + 비즈니스 맥락 UX 추천
koux audit --diff --advise               # git 변경분 검수 + 도메인 UX 대안 문구 추천
```

## 프로젝트별 설정 `.koux.yaml`

```yaml
tone: b2b                 # friendly(해요체) | b2b(단정체) | formal(합쇼체)
product: "PCB 제조 MES/ERP 관리 시스템"
concepts:
  카드: "구 ERP 사양카드(작업지시서) — 사용자 문구에는 '사양카드' 또는 '작업지시서'로 풀어 쓰기"
  지점: "로봇이 멈춰 스캔하는 측정 지점"
exclude: ["legacy/**"]
include: ["**/*.mdx"]
glossary:                 # 기본 glossary에 키 단위로 병합
  examples:
    - {bad: "워크스페이스를 전환합니다", good: "워크스페이스 바꾸기", reason: "팀 용어", component: button}
```

의도한 문구라면 해당 줄이나 바로 윗줄에 `koux-ignore` 주석을 달면 검사에서 빠집니다.

## 환경변수

| 키 | 기본값 | 설명 |
|---|---|---|
| `KOUX_MODEL` | `gemma3:12b` | 모델 태그 |
| `KOUX_BASE_URL` | `http://localhost:11434/v1` | OpenAI 호환 서버 |
| `KOUX_DEFAULT_TONE` | `friendly` | 기본 톤 |
| `KOUX_API_KEYS` | (없음) | 쉼표로 구분한 클라이언트 키. 비어 있으면 인증이 꺼집니다 |
| `KOUX_RATE_LIMIT_PER_MIN` | `120` | 키별 분당 요청 수 |
| `KOUX_LOG_LEVEL` | `info` | `quiet` · `info` · `debug` · `trace` |
| `KOUX_LOG_FILE` | (없음) | 요청 단위 JSONL 기록 |
| `KOUX_SERVER_URL` / `KOUX_CLIENT_KEY` | (없음) | 훅이 쓸 팀 서버와 키 |
| `KOUX_HOOK_TIMEOUT` / `KOUX_STOP_WAIT` | `150` / `80` | 백그라운드 검수 작업 전체 기한, 종료 게이트 대기(초) |
| `KOUX_BATCH_SIZE` / `KOUX_REQUEST_TIMEOUT` | `5` / `60` | 한 번에 보낼 문구 수, LLM 호출 1번의 타임아웃(초) |
| `KOUX_VERIFY` / `KOUX_VERIFY_MIN_SIMILARITY` | `true` / `0.8` | 바뀐 문구를 한 번 더 물어 원문에 문제가 없고 수정 폭이 작으면(유사도 ≥ 값) 원문으로 되돌림. 훅은 모든 문구를 검수한 뒤 남는 시간에만 검증하고, 종료 게이트가 결과를 보여 주면 멈춥니다 |

환경변수는 `~/.koux/.env`에 적어 둘 수도 있습니다. 보안상 작업 중인 저장소의 `.env`는 읽지 않습니다. 훅 진단 로그는 `~/.koux/logs/hook.log`에 남습니다.

## 품질 평가

```bash
koux eval eval/final2.jsonl --auto --batch 5          # 훅과 같은 조건
koux eval eval/holdout.jsonl --auto --batch 5 --shuffle 1 --repeat 3 --out r.json
```

- `eval/holdout.jsonl`, `eval/final.jsonl`, `eval/final2.jsonl`: 모두 프롬프트 예시와 겹치지 않는지 테스트로 검사합니다. final2는 2026-12-05 판정에 쓴 뒤 실패 사례를 확인했으므로 이제 튜닝용입니다. 다음 판정은 새 셋으로 합니다.
- 기존 `eval/evalset.jsonl`은 프롬프트 예시와 겹쳐서 판단력 측정에 쓰지 않습니다.

맥 24GB, `gemma3:12b`, 배치 5 기준(2026-12-05, final2 80건)은 다음과 같습니다.

- 과교정 25%(단일 모드 52.5%), 고칠 문구 고침 95%, 변수 누락 0, JSON 실패 0%
- 호출 p95 16.9초, 문구당 3.1초. 20개를 편집한 직후 종료해도 80초 안에 모두 검수됩니다.
- 자세한 내용: `docs/superpowers/specs/2026-12-04-batch-reliability-goals.md`
