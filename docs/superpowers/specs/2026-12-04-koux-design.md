# koux — 한국어 UX 라이팅 강제 하네스 설계

작성일: 2026-12-04 · 원본 기획: `design_doc.md`(한국어 UX 라이팅·윤문 전용 MCP 서버 설계 문서). 이 문서는 원본을 대체하지 않고, 대화로 확정된 변경과 구현 결정을 덧씌운다. 충돌 시 이 문서가 우선한다.

---

## 1. 의도 (Why)

Claude Code·Codex·Cursor·Gemini CLI 같은 코딩 에이전트로 프론트엔드를 만들면 화면 속 한국어 카피가 직역투로 나온다("이 줄을 뺍니다", "당신의 계정이 삭제되었습니다"). 사용자는 **에이전트에 koux를 붙이기만 하면, 에이전트가 쓰는 한국어 UI 카피가 자연스럽게 나오도록 강제**되는 장치를 원한다.

koux는 두 덩어리다.

1. **엔진(서버)**: 모델을 감싸 윤문 생성 전 과정을 통제하는 하네스. MCP 툴과 HTTP API로 노출.
2. **강제 장치(에이전트 연동)**: 에이전트가 파일을 고칠 때마다 한국어 카피를 자동 검수하고, 고치지 않으면 작업을 끝내지 못하게 하는 훅 + 지침.

## 2. 목표 · 비목표 · 안티골

**목표**
- 별도 웹 UI 없는 MCP 서버. stdio(개인) / streamable-http(팀 공유, 맥 미니) 둘 다.
- 윤문은 **모델 하나가 판단과 윤문을 함께** 수행(사용자 결정). 규칙 기반 사전 필터 없음.
- 생성 과정 전부를 서버가 통제·기록(하네스): 입력 정리 → 프롬프트 조립 → 호출 → 파싱 → 검증 → 자가 수정 → 폴백 → 기록.
- 추론 백엔드는 `ModelAdapter`로 분리. 이번 범위는 `OpenAICompatAdapter`만 구현(Ollama/mlx_lm.server/vLLM/클라우드 API 공통).
- 지원 에이전트 **전부**에서 강제: Claude Code, Codex CLI, Cursor(현 Grok Build Agents Window), Gemini CLI.
- 단순한 API 키 인증, 키별 요청 제한, 레벨별 상세 로그.
- Claude Code 같은 **보기 좋은 터미널 UI**: 그라데이션 로고 배너, 상태 패널, 컬러 요청 로그.

**비목표**
- 웹 에디터·대시보드, 사용자/키 관리 시스템(발급·폐기 CLI 등). 키는 환경변수 목록일 뿐.
- 장문 창작. UI 카피와 짧은 안내 문구만.
- 이번 범위에서 `PyTorchAdapter`, `MLXAdapter`, LoRA 학습 (원본 Phase 2·3). 인터페이스 자리만 남긴다.

**안티골 (돌아가도 실패인 경우)**
- 멀쩡한 문구를 과교정해 diff를 어지럽히는 것.
- i18n 변수·태그를 망가뜨리는 것.
- 강제 장치가 에이전트를 무한 루프에 빠뜨리거나, koux 서버가 죽었을 때 에이전트 작업 전체를 막는 것.
- 훅 때문에 편집마다 체감될 만큼 느려지는 것.

## 3. 접근 방식 (Approaches)

**윤문 엔진**

| 안 | 내용 | 결과 |
|---|---|---|
| A. 모델 하나가 판단+윤문 | 묶음으로 보내면 고칠 것만 수정안 반환 | **채택** (사용자 선택) |
| B. 작은 판단 모델 → 큰 윤문 모델 | 앞단 게이트로 속도 확보 | 보류. 판단 모델이 놓친 건 영영 못 잡음. 추후 데이터가 쌓이면 재검토 |
| C. 규칙 우선 필터 | glossary 안티패턴으로 먼저 거름 | **기각**. 사용자: "문맥을 판단해야 해서 일반화가 쉽지 않다" |

결과적으로 `glossary.yaml`은 **필터가 아니라 프롬프트에 들어가는 참고서**(톤 정의·컴포넌트 설명·좋은/나쁜 예)다. 코드 검사는 판단이 필요 없는 기계적 보존(변수·태그·JSON 구조·ID 매칭)에만 쓴다.

**강제 방식**

| 안 | 강도 | 결과 |
|---|---|---|
| 지침만 (MCP instructions + CLAUDE.md/AGENTS.md 템플릿) | 약함, 에이전트가 건너뛸 수 있음 | 기본 레이어로 포함 |
| 편집 후 훅 + 종료 게이트 | 강함 | **채택**. 4개 에이전트 공통 구조 |

## 4. 전체 구조

```
┌──────────── 코딩 에이전트 (Claude Code / Codex / Cursor / Gemini) ───────────┐
│  파일 편집 ──▶ [post-edit 훅] ──▶ koux hook CLI ─┐                            │
│  작업 종료 ──▶ [stop 훅]      ──▶ koux hook CLI ─┤   MCP 툴 직접 호출 ──┐       │
└──────────────────────────────────────────────────┼─────────────────────┼──────┘
                                                   ▼                     ▼
                                     POST /v1/audit (HTTP)      MCP (stdio | streamable-http)
                                                   └──────────┬──────────┘
                                                              ▼
                                        ┌──── koux 엔진 (하네스 파이프라인) ────┐
                                        │ 정리 → 조립 → 호출 → 파싱 → 검증       │
                                        │ → 자가수정 → 폴백 → 기록              │
                                        └──────────────┬───────────────────────┘
                                                       ▼
                                          AdapterRegistry → OpenAICompatAdapter
                                                       ▼
                                          Ollama / mlx_lm.server / vLLM / API
```

엔진은 **라이브러리**다. MCP 서버, HTTP API, `koux check` CLI, 훅 CLI(서버 없이 쓰는 경우)가 모두 같은 엔진을 호출한다.

## 5. 엔진: 하네스 파이프라인

요청 하나(단건이든 묶음이든)는 고유 `request_id`를 받고 아래 단계를 거친다. 모든 단계는 소요시간과 입출력을 trace로 남긴다.

1. **입력 정리**
   - i18n 변수·인라인 태그(`{name}`, `{{count}}`, `%s`, `%(x)s`, `<b>`, `</b>`, `<0>`…)를 자리표시자(`⟦0⟧` 등)로 치환하고 매핑을 보관.
   - 앞뒤 공백·줄바꿈 정리(복원 시 되돌림). 한글이 없는 항목은 검사 대상에서 제외(`changed:false`).
   - 묶음을 `batch_size`(기본 20, 설정) 단위로 분할.
2. **프롬프트 조립**: 시스템 프롬프트(역할 + 출력 JSON 스키마) + `glossary.yaml`에서 해당 톤 정의, 등장한 `component_type`들의 설명·예시, 관련 good/bad 예시 + 항목별 `context`. 템플릿은 파일(`prompts/*.j2` 또는 `.txt`)로 분리해 코드 수정 없이 교체 가능.
3. **모델 호출**: 어댑터에 `messages`, `temperature`(기본 0.2), `max_tokens`, 타임아웃 전달. JSON 모드를 백엔드가 지원하면 사용(`response_format`), 미지원이면 생략.
4. **파싱**: 코드펜스·여분 텍스트 속 JSON 추출(첫 균형 잡힌 `{…}`/`[…]` 탐색), 항목 `id`로 매칭.
5. **검증** (기계적, 판단 없음)
   - JSON 스키마 위반, 누락된 `id`, 알 수 없는 `id`.
   - 자리표시자 집합이 원문과 다름(누락·추가·변형).
   - 빈 문자열, 원문과 동일한데 `changed:true`.
6. **자가 수정**: 실패 항목만 모아 "무엇이 틀렸는지"를 덧붙여 재요청. 최대 `max_repair`(기본 2)회.
7. **폴백**: 그래도 실패하면 해당 항목은 원문 유지, `changed:false`, `fallback_reason` 기록. 모델 서버 장애 시 전 항목이 이 경로로 간다. (규칙 기반 대체 윤문은 없다.)
8. **기록**: 자리표시자 복원 → 응답. 요청 단위 trace를 로그(레벨별)와 JSONL에 기록.

**출력 계약** (원본 5장 유지 + 확장)
- `polish_ui_copy` → `{original, polished, changed, reason, tone, adapter, request_id}`
- `audit_ui_copies` → `{checked_count, issue_count, issues:[{id, original, suggested, reason}], request_id}` — 고칠 것만 반환.
- `get_ux_guidelines` → 현재 glossary 요약, 톤 목록, 컴포넌트 목록, 활성 어댑터/모델, 서버 버전.

**동시성**: 모델 호출 동시 실행 수 상한(`max_concurrency`, 기본 2 — 24GB 맥 미니 기준) 세마포어. 초과 요청은 대기.

## 6. glossary.yaml

- `tones`: `friendly`(해요체), `b2b`(단정한 SaaS체), `formal`(합쇼체) — 기준 설명 + 예문.
- `component_rules`: 10개 컴포넌트(`button`, `modal_title`, `modal_body`, `toast`, `placeholder`, `error`, `empty_state`, `label`, `tooltip`, `general`) — 각 설명과 good/bad 예시. **판정 규칙이 아니라 프롬프트 예시**다.
- `examples` (원본의 `anti_patterns`): `bad → good` + 이유. 프롬프트에 few-shot으로 들어감. 항목이 많아지면 컴포넌트·톤이 맞는 것만 상한 N개 선택.
- 기본 glossary는 패키지 내장, `KOUX_GLOSSARY_PATH`로 서버 전역 파일 지정 시 **키 단위 병합**.
- **프로젝트별 설정 `.koux.yaml`** (저장소 루트, *내 결정*): `tone`, `glossary` 덮어쓰기(같은 구조), 대상 파일 패턴, 제외 경로. 훅과 `koux check`가 이 파일을 찾아 요청에 `tone`과 `glossary_overrides`를 실어 보낸다. 서버는 요청 단위로 내장 → 서버 전역 → 요청 덮어쓰기 순으로 병합. 이렇게 하면 팀 서버 하나로 톤이 다른 여러 프로젝트를 처리할 수 있다. MCP 툴에도 선택 필드 `glossary_overrides`를 추가.
- 초기 내용은 원본 문서의 사례들로 시드하고 각 컴포넌트 3~5개 예시를 빌더가 작성.

## 7. 인터페이스

### 7.1 MCP
- 툴 3개(원본 5장). 서버 `instructions`에 "한국어 UI 문자열을 작성·수정했다면 커밋/종료 전에 `audit_ui_copies`를 호출하고, 반환된 issues를 최소 diff로 반영하라"를 넣는다.
- FastMCP 사용. 미들웨어로 툴 호출 타이밍·로그.

### 7.2 HTTP API (streamable-http 모드에서 같은 프로세스)
- `POST /v1/audit` — `audit_ui_copies`와 같은 입출력. 훅 전용 확장 필드: 항목별 `file`, `line`, `context`(주변 코드).
- `GET /health` — 인증 없이 모델 연결 상태 포함.
- FastMCP `custom_route`는 인증 미들웨어가 적용되지 않으므로 `/v1/*`은 핸들러에서 직접 키를 검사한다.

### 7.3 CLI (`koux`)
- `koux serve [--transport stdio|http] [--host] [--port]` — 서버 기동. http에서만 배너 전체 표시.
- `koux check "문구" [--type button] [--tone friendly] [--context ...]` — 터미널에서 바로 윤문(배너와 같은 스타일 출력). *빌더 편의용 제안, 사용자 미확정.*
- `koux hook <agent> <event>` — 훅 엔트리포인트(10장).
- `koux install <agent> [--project|--user]` — 해당 에이전트 설정 파일에 MCP 등록 + 훅 + 지침 템플릿 추가. 기존 설정은 병합(덮어쓰지 않음), 변경 전 백업.
- `koux eval <evalset.jsonl>` — 평가셋 실행 후 결과표(변경률, 변수 보존 실패, 평균 지연, 사람 정답과의 일치 여부 표시) 출력.

## 8. 설정

`pydantic-settings`로 환경변수 + `.env`. 주요 키:

| 키 | 기본값 | 설명 |
|---|---|---|
| `KOUX_BACKEND` | `openai_compat` | 어댑터 이름 |
| `KOUX_BASE_URL` | `http://localhost:11434/v1` | Ollama 기본 |
| `KOUX_MODEL` | `gemma3:12b` | 모델 태그는 설정값. 실제 태그는 구현 시 확인 |
| `KOUX_API_BASE_KEY` | 없음 | 상류(클라우드) API 키 |
| `KOUX_DEFAULT_TONE` | `friendly` | *내 제안, 사용자 미확정* |
| `KOUX_API_KEYS` | 없음 | 쉼표 구분 클라이언트 키. 비면 인증 꺼짐 + 배너 경고 |
| `KOUX_RATE_LIMIT_PER_MIN` | `120` | 키별 분당 요청 수 (훅이 편집마다 호출하므로 넉넉히) |
| `KOUX_MAX_ITEMS` / `KOUX_MAX_CHARS` | `200` / `500` | 묶음 항목 수, 항목당 글자 수 상한 |
| `KOUX_LOG_LEVEL` | `info` | `quiet`·`info`·`debug`·`trace` |
| `KOUX_LOG_FILE` | 없음 | 지정 시 JSONL 기록 |
| `KOUX_GLOSSARY_PATH` | 내장 | 프로젝트 glossary |
| `KOUX_SERVER_URL` / `KOUX_CLIENT_KEY` | 없음 | 훅 CLI가 붙을 서버와 키. 없으면 엔진을 프로세스 내에서 직접 실행 |
| `KOUX_HOOK_TIMEOUT` | `60`(초) | 백그라운드 검수의 서버 호출 타임아웃 |
| `KOUX_STOP_WAIT` | `60`(초) | 종료 게이트가 진행 중 검수를 기다리는 최대 시간 |

## 9. 인증 · 제한 · 로그

**인증**: HTTP 모드에서 `Authorization: Bearer <키>`가 `KOUX_API_KEYS` 중 하나와 일치해야 한다(상수 시간 비교). MCP 엔드포인트는 FastMCP `StaticTokenVerifier`(환경변수에서 생성), `/v1/*`은 자체 검사. stdio는 인증 없음. 로그에는 키 앞 4자리만.

**제한**: 키별 분당 요청 수(메모리 토큰 버킷, 프로세스 재시작 시 초기화로 충분). 초과 시 429 + `Retry-After`. 묶음 항목 수·글자 수 초과는 400과 이유. 인증 꺼짐이면 클라이언트 IP 기준으로 같은 제한.

**로그 레벨**

| 레벨 | 터미널 |
|---|---|
| `quiet` | 배너, 경고, 에러 |
| `info` | + 요청 한 줄 요약: 시각, 키(앞 4자리), 툴/엔드포인트, 검수 n건 → 수정 m건, 소요시간 |
| `debug` | + 항목별 원문 → 수정문, 이유, 검증 결과, 재시도/폴백 발생 |
| `trace` | + 단계별(①~⑧) 소요시간, 조립된 프롬프트 전문, 모델 원본 응답 |

모든 로그는 **stderr**로 나간다(stdio 모드에서 stdout은 MCP 채널). JSONL 파일은 레벨과 무관하게 요청 단위 전체 trace를 기록(원본 7.2의 데이터 플라이휠 재료). JSONL에는 키 원문을 쓰지 않는다.

## 10. 강제 장치 (에이전트 연동)

### 10.1 공통 흐름 — "편집은 안 기다리고, 결과는 최대한 일찍" (사용자: 알아서 되게)

편집마다 모델을 기다리면 느리고, 끝에 몰아서 고치면 그 사이 작성된 테스트·스냅샷이 옛 문구를 참조해 깨진다. 그래서 **비동기 검수 + 다음 편집 때 전달 + 종료 게이트**의 혼합으로 간다.

```
[post-edit 훅]  (즉시 반환, 목표 < 300ms)
   → 대상 파일인가? (.tsx .jsx .ts .js .vue .svelte, locales/ko*.json, *.ko.json 등; 설정 가능)
   → 바뀐 부분에서 한글 포함 문자열 추출 (주석·console.*·테스트 파일·koux-ignore 제외)
   → 이미 통과·koux가 제안했던 문자열이면 건너뜀 (캐시)
   → 새 문자열이 있으면 백그라운드 검수 작업 시작 (분리된 프로세스 또는 서버 job;
     항목마다 file, line, 주변 ±5줄 context, 프로젝트 tone)
   → 이전 편집에서 끝난 검수 결과가 있으면 → 지금 피드백으로 전달 (해당 도구의 채널)
[stop 훅]  에이전트가 끝내려 할 때
   → 진행 중인 검수가 있으면 최대 KOUX_STOP_WAIT(기본 60초)까지 기다림
   → 세션 미해결 목록 확인: 각 항목의 원문이 아직 파일에 남아 있나?
   → 남아 있으면 종료 차단 + "아래 n건을 수정하라" 지시 (라운드 상한 내에서)
   → 없거나 상한 도달 → 통과 (상한 도달은 경고로 알림)
```

- 대부분 에이전트는 컴포넌트를 쓴 뒤 몇 번 더 편집하므로, 결과는 보통 테스트를 쓰기 전에 도착한다. 놓친 것은 종료 게이트가 잡는다.
- 백그라운드 검수의 서버 호출 타임아웃은 `KOUX_HOOK_TIMEOUT`(기본 60초). 시간 초과·실패 항목은 종료 게이트에서 한 번 재시도하고, 그래도 실패하면 통과(경고).

### 10.1.1 테스트·스냅샷 영향 처리

UI 문구는 테스트(`getByText("저장")`, 스냅샷, e2e 셀렉터)와 i18n 키 참조에 함께 묶여 있다. koux가 문구를 바꾸면 테스트가 깨지므로:

- 피드백을 만들 때 원문 문자열을 저장소에서 검색(`git grep -F`, 없으면 파일 순회; `node_modules`·빌드 산출물 제외)해 **같은 문구를 참조하는 테스트·스냅샷·다른 로케일 파일 위치**를 함께 알려준다.
- 지시문: "아래 문구를 수정하고, 함께 표시된 테스트·스냅샷의 기대값도 같이 바꾼 뒤 관련 테스트를 다시 실행하라." 스냅샷 파일(`__snapshots__/*.snap`)은 직접 고치지 말고 테스트 러너의 업데이트 명령으로 갱신하라고 안내.
- 테스트 파일 속 한글은 검수 대상이 아니다(소스 문구를 따라가는 쪽이므로).
- 종료 게이트 통과 조건은 "원문이 소스에서 사라졌는가"만 본다. 테스트 실행 여부는 강제하지 않는다(에이전트·프로젝트마다 테스트 명령이 달라서).

- **컴포넌트 판단**: 훅 경로에서는 에이전트가 `component_type`을 주지 않는다. 주변 코드(±5줄, JSX 태그·prop 이름 포함)를 `context`로 보내고 모델이 `component_type`을 추론하게 한다(`component_type: "auto"`). 이유: 사용자는 에이전트의 자발적 협조 없이 강제되길 원하고, 판단은 문맥으로 해야 한다고 했다.
- **세션 상태**: `~/.koux/state/<agent>-<session_id>.json` (미해결 항목, 통과 캐시 해시, 라운드 수). 7일 지난 파일은 정리.
- **루프 종료 장치**: (1) koux가 제안한 문구는 해시로 기록해 재검사하지 않음 (2) 파일당/세션당 종료 차단 라운드 상한(기본 3) (3) 소스에 `koux-ignore` 주석이 있는 줄은 제외 (4) 각 도구의 내장 루프 장치(`stop_hook_active`, `loop_count`/`loop_limit`) 병행.
- **실패 시 통과 (fail-open)**: 서버 미응답·타임아웃·에러면 훅은 경고만 남기고 통과. 에이전트 작업을 절대 막지 않는다.
- **성능**: 바뀐 부분만 검사(파일 전체 X). 새 한글 문자열이 없으면 서버 호출 없이 즉시 종료.
- **서버 없이(stdio 사용자)**: `KOUX_SERVER_URL`이 없으면 훅 CLI가 엔진을 프로세스 내에서 실행(Ollama 직접 호출).

### 10.2 에이전트별 매핑 (2026-12-04 공식 문서 확인 기준)

| | post-edit 이벤트 | 편집 내용 얻기 | 편집 직후 피드백 | 종료 게이트 | 설정 위치 |
|---|---|---|---|---|---|
| **Claude Code** | `PostToolUse` matcher `Edit\|Write\|MultiEdit` | `tool_input.file_path` + `new_string`/`content` | `hookSpecificOutput.additionalContext` (모델에 보임, 강제는 아님) | `Stop` → `decision:"block"` + `reason`, `stop_hook_active` 확인 (내장 상한 8회) | 플러그인(`hooks/hooks.json` + `.mcp.json`) 또는 `.claude/settings.json` |
| **Codex CLI** | `PostToolUse` matcher `apply_patch\|Edit\|Write` | `tool_input.command`의 패치 텍스트를 파싱해 파일·추가 줄 추출 (패치 문법 미문서화 → 실제 페이로드로 검증) | `decision:"block"` + `reason` → 도구 결과를 피드백으로 대체하고 모델이 이어서 작업 | `Stop` → `decision:"block"` + `reason`, `stop_hook_active` | `.codex/hooks.json` 또는 `~/.codex/hooks.json` + `config.toml` MCP 등록. **훅은 `/hooks`에서 사용자 신뢰 승인 필요** |
| **Cursor** (Grok Build Agents Window) | `postToolUse` matcher `Write` (`afterFileEdit`은 출력 채널 없음 → 상태 기록용으로만) | `afterFileEdit`의 `file_path`, `edits[].new_string`; `postToolUse`의 `Write` `tool_input` 구조는 미문서화 → 검증 | `additional_context` | `stop` → `followup_message` (다음 사용자 메시지로 자동 제출), `loop_count`, `loop_limit` | `.cursor/hooks.json` (`version:1`) + `.cursor/mcp.json`. HTTP 훅 타입 없음 → command |
| **Gemini CLI** | `AfterTool` matcher `write_file\|replace` | `tool_input.file_path` + `content`/`new_string` | `hookSpecificOutput.additionalContext` (도구 결과에 덧붙음, 강제 아님) | `AfterAgent` → `decision:"deny"` + `reason` (새 프롬프트로 전달), `stop_hook_active` | `.gemini/settings.json`. 타임아웃 단위 ms |

모든 훅은 `koux hook <agent> <event>` 하나로 들어와 **에이전트별 입출력 변환기**만 다르게 탄다. 핵심 로직(추출·검수·상태·게이트)은 공통.

**지원 수준** (사용자: 지금 쓸 수 있는 건 2개, 나머지는 알아서 되게)
- **검증 대상**: Claude Code(로컬 2.1.322), Codex CLI(로컬 0.167.1). 실제 설치본으로 페이로드 확인·종단 테스트.
- **문서 기준(미검증)**: Cursor, Gemini CLI. 변환기와 설치 템플릿은 넣되 README에 "미검증" 표기.
- **Antigravity**: 로컬에 앱이 있음. 구현 시 훅 지원 여부를 확인해 있으면 같은 구조로 추가, 없으면 지침 레이어(10.3) + MCP 등록만.
- `koux install`은 인자 없이 실행하면 **설치된 에이전트를 자동 감지**(`claude`, `codex`, `gemini`, `~/.cursor`, Antigravity 설정 디렉터리 등)해 감지된 것 전부에 MCP 등록 + 훅 + 지침을 넣고, 무엇을 했는지 표로 출력한다. Codex는 마지막에 "`/hooks`에서 koux 훅을 신뢰 승인하세요" 안내.

**주의 (확인된 위험)**
- Cursor 문서는 현재 Grok Build 이름으로 리다이렉트된다. Cursor 앱 자체 동작은 실제 설치본에서 로그 훅으로 페이로드를 찍어 검증해야 한다.
- Gemini CLI는 무료/Google One 사용자 대상으로 2026-06-18부터 Antigravity CLI로 대체됐다는 공지가 있다. Gemini CLI 지원은 하되 Antigravity는 이번 범위 밖.
- Bash/셸로 파일을 고치면(예: `sed`) 대부분 도구에서 post-edit 훅이 안 뜬다. 종료 게이트에서 git 기준 변경 파일을 훑는 보강은 **빌더 판단**(비용 대비 효과 보고 결정).

### 10.3 지침 레이어 (약한 강제, 전 에이전트)
- MCP `instructions`(7.1).
- `koux install`이 `CLAUDE.md` / `AGENTS.md` / `.cursor/rules/koux.mdc` / `GEMINI.md`에 짧은 규칙 블록을 추가: 한국어 UI 카피 작성 시 컴포넌트 역할에 맞게 쓰고, 작성 후 `audit_ui_copies`로 검수하며, koux 피드백은 그대로 반영.

## 11. 터미널 UI

Rich 기반. 모두 stderr.

```
  ██╗  ██╗ ██████╗ ██╗   ██╗██╗  ██╗     ← 코랄→보라 그라데이션
  ██║ ██╔╝██╔═══██╗██║   ██║╚██╗██╔╝
  █████╔╝ ██║   ██║██║   ██║ ╚███╔╝
  ██╔═██╗ ██║   ██║██║   ██║ ██╔██╗
  ██║  ██╗╚██████╔╝╚██████╔╝██╔╝ ██╗
  ╚═╝  ╚═╝ ╚═════╝  ╚═════╝ ╚═╝  ╚═╝
  한국어 UX 라이팅 하네스 · v0.1.0

╭─ 서버 상태 ──────────────────────────────────╮
│  ● 전송      streamable-http                 │
│  ● 주소      http://192.168.0.12:8000/mcp    │
│  ● 백엔드    openai_compat → Ollama          │
│  ● 모델      gemma3:12b       ✓ 연결됨        │
│  ● 기본 톤   friendly (해요체)                 │
│  ● 인증      키 3개 · 분당 120회               │
│  ● 로그      info · ~/.koux/logs/koux.jsonl   │
╰──────────────────────────────────────────────╯

 14:02:11  a1b2  audit_ui_copies   12건 → 3건 수정   1.8s
 14:02:15  a1b2  polish_ui_copy    "이 줄을 뺍니다" → "줄 삭제"   0.4s
```

- 모델 미연결이면 `✗ 연결 안 됨` + 해결 힌트 한 줄(예: `ollama serve` / `ollama pull <모델>`). 서버는 계속 뜬다(요청은 폴백 경로).
- 인증 꺼짐이면 노란 경고 줄.
- 오래 걸리는 요청은 스피너. 비대화형 터미널(`isatty` 거짓)이면 색·스피너 없이 평문.
- stdio 모드: 배너는 축약판(로고 한 줄 + 상태)만 stderr로.

## 12. 스택 (내 결정, 사용자 미확정)

Python 3.12, `uv`, `fastmcp`(최신 안정판, 4.x로 확인됨 — 구현 시 버전 고정), `httpx`, `pydantic` v2 + `pydantic-settings`, `rich`, `typer`(CLI), `pyyaml`, `pytest`. 배포는 `uv tool install` 가능한 단일 패키지 `koux`.

## 13. 평가

- `eval/evalset.jsonl`: `{id, text, component_type, tone, context?, expected?}`. 원본 문서 사례 + 빌더가 30~50건 시드. 100~200건 확장은 사용자 몫.
- `koux eval`이 출력: 항목별 원문/제안/정답, 변수 보존 실패 수, 과교정(정답이 "그대로"인데 바꾼 것) 수, 평균·p95 지연, JSON 파싱 실패율. 모델 비교는 `KOUX_MODEL`만 바꿔 두 번 실행.
- **1단계 합격선** (*내 결정, 써보고 조정*): 변수·태그 누락 0건, JSON 파싱 최종 실패 2% 미만(자가 수정 후), 과교정 10% 미만, 단건 p95 3초 이내·20건 묶음 p95 15초 이내(맥 24GB, 12B 4-bit 기준). 과교정이 계속 넘으면 프롬프트·모델 교체를 먼저 시도하고, 그래도 안 되면 판단 게이트(접근 B) 재검토.

## 14. 만드는 순서

1. 엔진 + `OpenAICompatAdapter` + glossary + `koux check` + `koux eval` → 품질 확인
2. MCP 서버(stdio/http) + HTTP API + 인증·제한·로그 + 터미널 UI
3. 훅 공통 코어(추출·상태·게이트) + Claude Code 연동 → 실사용 검증
4. Codex → Cursor → Gemini 변환기 + `koux install`

각 에이전트 연동은 먼저 "페이로드를 그대로 파일에 찍는 로그 훅"으로 실제 입력 구조를 확인한 뒤 변환기를 쓴다(문서 미기재 항목이 많음).

## 15. 빌더에게 맡기는 것
- 프롬프트 문구, glossary 초기 예시 내용, 자리표시자 기호 선택.
- 한글 문자열 추출 방식(정규식 vs tree-sitter) — 단, JSX 텍스트 노드·문자열 리터럴·템플릿 리터럴·i18n JSON 값을 잡아야 함.
- 상태 파일 포맷, 통과 캐시 해시 방식.
- 패키지 내부 모듈 구성.

## 16. 출처
- Claude Code hooks: https://code.claude.com/docs/en/hooks.md , plugins: https://code.claude.com/docs/en/plugins/components.md
- Codex hooks: https://developers.openai.com/codex/hooks
- Cursor hooks: https://cursor.com/docs/hooks (→ docs.grok.com/build/agents-window/hooks)
- Gemini CLI hooks: https://geminicli.com/docs/hooks/reference/
- FastMCP: https://gofastmcp.com/servers/auth/token-verification , https://gofastmcp.com/deployment/http
