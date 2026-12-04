# 프로젝트 관례 따르기·중요 용어 보호·자동 설정 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 저장소의 기존 문구로 말투·단어 관례와 품질을 점수화해 그만큼 따르고, 중요 용어는 검증 단계에서 강제로 지키며, `koux init`이 `.koux.yaml`을 자동으로 만든다.

**Architecture:** 프로젝트 규칙은 `Glossary.project`(새 필드) 하나로 엔진까지 간다. 이미 훅·서버·CLI가 쓰는 `overrides` 통로라서, 로컬과 팀 서버 경로가 같은 코드를 탄다. 프로필은 `koux/profile.py`가 만든다(코드로 세고, LLM은 품질 표본 검수와 용어 후보 고르기에만 쓴다). 결과는 `.koux.yaml`의 `auto:` 블록에 텍스트 교체로 쓴다.

**Tech Stack:** Python 3.12, pydantic, typer/rich, PyYAML, pytest(FakeAdapter).

**Spec:** `docs/superpowers/specs/2026-12-05-project-conventions-design.md`

## Global Constraints
- 규칙 기반 필터로 문구를 검수 대상에서 빼지 않는다. 프로필은 판단 재료일 뿐이다.
- 관례를 이유로 객관적 문제(번역투, 탓하는 표현, 컴포넌트 규칙 위반)를 통과시키지 않는다.
- 형태소 분석기 같은 무거운 의존성은 추가하지 않는다.
- 시스템 프롬프트는 고정한다(KV 캐시). 프로젝트 블록은 사용자 메시지 앞부분에 둔다.
- 따라갈 정도 f = c × q', q' = min(1, q / (1 − fp)). 강하게 f ≥ 0.7, 약하게 0.4 ≤ f < 0.7, 무시 f < 0.4. 문구 15개 미만이면 따르지 않는다.
- 위쪽(사람이 쓴) 설정이 항상 `auto:`보다 우선한다.
- 용어는 ⟦n⟧로 가리지 않는다.
- 프로필 생성은 검수 작업과 겹치지 않는다(G1 여유 6~12초).
- 기존 G1~G6이 나빠지지 않는다. 런타임에 읽는 프롬프트 파일은 eval 도중 고치지 않는다.

## Review Focus
1. `.koux.yaml`이 없거나 `auto:` 표시줄이 없는 파일에 `koux init`을 돌릴 때: 위쪽 내용과 주석이 한 글자도 바뀌지 않아야 한다 (Task 3 테스트).
2. 보호 용어가 조사와 붙은 경우(`레이저 커팅을`): 원문에 용어가 있으면 수정문에도 부분 문자열로 있어야 통과, 띄어쓰기만 다른 경우(`레이저커팅`)도 통과 (Task 1 테스트).
3. 원문에 없는 보호 용어는 검사하지 않는다: 용어 목록이 길어도 무관한 문구가 폴백되면 안 된다 (Task 1 테스트).
4. 문구가 15개 미만이거나 git 저장소가 아닌 곳에서 `koux init`: 근거 부족만 기록하고 실패하지 않는다 (Task 3 테스트).
5. 팀 서버 경로: 프로젝트 블록이 `glossary_overrides`에 실려 서버 크기 제한(`MAX_OVERRIDES_BYTES`) 안에 들어가야 한다. 예시 문구·용어 수에 상한을 둔다 (Task 1 테스트).

---

### Task 1: 프로젝트 규칙 통로와 용어 강제

**Files:**
- Modify: `src/koux/glossary.py` (ProjectRules, Glossary.project)
- Modify: `src/koux/projectcfg.py` (terms, avoid, ignore_terms, auto; `project_overrides`, `effective_tone`)
- Modify: `src/koux/prompt.py`, `src/koux/prompts/user.md` (`$project_block`)
- Modify: `src/koux/engine.py` (`_validate`의 term_dropped, `_NOTE`)
- Modify: `src/koux/hooks/core.py:107`, `src/koux/cli.py` (check·eval이 `project_overrides`와 `effective_tone` 사용)
- Test: `tests/test_project_rules.py`

**Interfaces:**
- Produces:
  - `class ProjectRules(BaseModel): terms: list[str] = []; avoid: dict[str, str] = {}; guidance: list[str] = []; samples: list[str] = []`
  - `Glossary.project: ProjectRules | None = None`
  - `ProjectConfig`에 `terms: list[str] = []`, `avoid: dict[str, str] = {}`, `ignore_terms: list[str] = []`, `auto: dict | None = None`
  - `project_overrides(cfg: ProjectConfig) -> dict | None`: `cfg.glossary`에 `{"project": {...}}`를 합친 dict. terms = 위쪽 terms + auto 후보 − ignore_terms(최대 30개). guidance와 samples는 auto의 축별 follow로 만든다(강하게: 지시문과 예시 최대 3개, 약하게: "관례에 맞는 문구는 그대로 둔다" 지시문만).
  - `effective_tone(cfg: ProjectConfig, default: Tone) -> Tone`: 위쪽 tone > auto tone(follow ≥ 0.7) > default.
- 상수: `MAX_TERMS = 30`, `MAX_SAMPLES = 3`, `FOLLOW_STRONG = 0.7`, `FOLLOW_WEAK = 0.4`, `MIN_STRINGS = 15` (`projectcfg.py`)

- [ ] **Step 1: 실패하는 테스트 작성** `tests/test_project_rules.py`
  - `test_dropped_term_is_repaired_then_kept`: terms=["레이저 커팅"], 원문 "레이저 커팅을 시작합니다", 첫 응답 "절삭을 시작할게요", 두 번째도 같으면 → 결과 changed False, fallback_reason이 "term_dropped"로 시작. 두 번째 호출 사용자 메시지에 "용어 '레이저 커팅'" 포함.
  - `test_term_kept_with_spacing_or_particle_passes`: 응답 "레이저커팅을 시작할게요" → changed True.
  - `test_absent_term_not_checked`: terms=["레이저 커팅"], 원문 "저장했습니다" → 한 번 호출로 정상 처리.
  - `test_project_block_in_user_message_not_system`: project guidance가 있으면 user 메시지에 들어가고 system 메시지는 project 없을 때와 같다.
  - `test_project_overrides_upper_wins_and_caps`: cfg.tone=b2b, auto tone friendly follow 0.9 → `effective_tone`은 b2b. terms 40개 → 30개. ignore_terms의 후보는 빠진다. `len(json.dumps(project_overrides(cfg)).encode()) < MAX_OVERRIDES_BYTES`.
  - `test_auto_tone_used_only_when_strong`: follow 0.6이면 default, 0.75면 auto 값. strings < 15면 무시.
- [ ] **Step 2: 실행해 실패 확인** — Run: `uv run pytest tests/test_project_rules.py -q` / Expected: ImportError 또는 AttributeError로 FAIL
- [ ] **Step 3: 구현**
  - 용어 검사는 `_squash`(공백 제거) 기준 부분 문자열. 원문(마스킹 전 `w.item.text`)에 있고 수정문에 없으면 `term_dropped: <용어>`. 노트: `"용어 '<용어>'를 바꾸지 말고 그대로 쓰세요."`
  - `_validate`에 glossary를 넘기기 위해 `_audit_batch`가 `glossary.project`의 terms를 `_validate(w, by_id, terms)`로 전달.
  - `$project_block`: project 없으면 빈 문자열. 있으면 "프로젝트 규칙:" 아래 terms("바꾸지 말 용어"), avoid("금지어 → 대체어, 금지어를 대체어로 고치는 것은 고칠 이유"), guidance, samples("이 프로젝트의 기존 문구 예") 줄.
  - 판단 순서 문장(용어 → 객관적 문제 → 관례 → 가이드)을 블록 첫 줄에 넣는다.
- [ ] **Step 4: 통과 확인** — Run: `uv run pytest -q` / Expected: 전체 통과
- [ ] **Step 5: 커밋** `feat: project rules reach the engine; protected terms enforced at validation`

### Task 2: 프로필 만들기

**Files:**
- Create: `src/koux/profile.py`
- Create: `src/koux/prompts/terms.md` (용어 후보 고르기)
- Modify: `src/koux/config.py` (`profile_fp: float = 0.12`, `profile_sample: int = 40`)
- Test: `tests/test_profile.py`

**Interfaces:**
- Consumes: `extract_strings`, `is_target`, `is_test_file` (hooks/extract.py), `Engine.run`
- Produces:
  - `collect_strings(root: Path, cfg: ProjectConfig) -> list[tuple[str, str]]` — (문구, 파일). `git ls-files`, 대상·비테스트·비생성 파일만, 문구 중복 제거. git이 아니면 `rglob`.
  - `speech_style(text: str) -> str | None` — "haeyo" | "hapsho" | None(종결어미 없음).
  - `axis(values: list[str]) -> tuple[str | None, float]` — (주된 값, 일관성 c).
  - `WORD_GROUPS: list[list[str]]` — 기본 동의어 묶음(예: `["삭제", "제거"]`, `["수정", "편집"]`, `["업로드", "올리기"]`, `["로그인", "로그 인"]`). 묶음마다 주된 단어와 c를 센다.
  - `async build_profile(root: Path, cfg: ProjectConfig, engine: Engine, settings: Settings) -> dict` — `auto:` 블록에 쓸 dict: `generated, strings, quality, tone{value,consistency,follow}, words{단어: follow}, term_candidates[{term,files,count}]`. 15개 미만이면 `{"generated", "strings", "insufficient": True}`.
- **설계와 다른 점:** 말투 태깅은 LLM 대신 종결어미 정규식으로 한다(결정적이고 호출 비용 0, 해요체/합쇼체 구분에 충분). 버튼 형태 축(명사형/동사형)은 이번 범위에서 빼고 톤·단어 축만 둔다. 둘 다 Task 5 측정에서 부족하면 되살린다.
- 품질 q: 표본(최대 `profile_sample`, 파일을 돌아가며 고른다, seed 고정)을 `engine.run(..., verify=True)`로 검수, 바뀌지 않은 비율. q' = min(1, q / (1 − profile_fp)). `profile_fp` 0.12는 final2·final3 배치 5 검증 포함 과교정률 평균.
- 톤 축: 종결어미가 있는 문구만 센다. "haeyo"→friendly, "hapsho"→b2b. follow = c × q'.
- 용어 후보: 코드가 2~12자 한글·영문 토큰과 2-그램을 세서 3개 파일 이상·5회 이상인 것 중 상위 60개를 뽑고, `terms.md`로 LLM에게 서비스 고유어만 고르게 한다(호출 1회, JSON `{"terms": [...]}`). 응답에 없는 단어를 지어내면 버린다(후보 목록에 있는 것만 채택).

- [ ] **Step 1: 실패하는 테스트** `tests/test_profile.py`
  - `test_speech_style`: "저장했어요"→haeyo, "저장했습니다"→hapsho, "다시 시도하세요"→hapsho, "저장"→None, "저장할까요?"→haeyo.
  - `test_collect_skips_tests_generated_and_dupes(tmp_path)`: git 저장소에 `src/A.tsx`, `src/A.test.tsx`, `src/generated/s.ts` → A.tsx 문구만, 같은 문구 한 번.
  - `test_build_profile_scores_and_follows`: 해요체 문구 20개 저장소, FakeAdapter가 모두 그대로 + terms 응답 → tone.value friendly, consistency 1.0, quality 1.0, follow 1.0.
  - `test_low_quality_lowers_follow`: 표본 절반을 고치는 응답 → quality ≈ 0.57(q 0.5 / 0.88), follow < 0.7.
  - `test_insufficient_strings`: 문구 10개 → `insufficient` True, LLM 호출 0.
  - `test_term_candidates_only_from_counted_list`: LLM이 후보에 없는 "절삭"을 내도 채택하지 않는다.
- [ ] **Step 2: 실패 확인** — Run: `uv run pytest tests/test_profile.py -q` / Expected: ModuleNotFoundError로 FAIL
- [ ] **Step 3: 구현** (위 Interfaces 대로)
- [ ] **Step 4: 통과 확인** — Run: `uv run pytest -q` / Expected: 전체 통과
- [ ] **Step 5: 커밋** `feat: build a project profile from existing copy`

### Task 3: `.koux.yaml` 자동 블록과 CLI

**Files:**
- Modify: `src/koux/projectcfg.py` (`AUTO_MARKER`, `write_auto_block`)
- Modify: `src/koux/cli.py` (`init`, `profile` 명령, `install --no-profile`)
- Test: `tests/test_init_cli.py`

**Interfaces:**
- Consumes: `build_profile` (Task 2), `project_overrides` (Task 1)
- Produces:
  - `AUTO_MARKER = "# --- koux auto: 아래는 \`koux init\`이 생성합니다. 수정은 위쪽에 하세요 ---"`
  - `write_auto_block(path: Path, auto: dict) -> None` — 표시줄 아래만 통째로 바꾼다. 파일이 없으면 표시줄과 블록만 쓴다. 표시줄이 없으면 끝에 빈 줄+표시줄+블록을 붙인다. 위쪽은 바이트 단위로 보존.
  - `koux init [PATH]`: 프로필을 만들고 `.koux.yaml`에 쓴 뒤 요약 표 출력. `koux profile [PATH]`: 표만 출력(파일 안 바꿈). 표: 축, 주된 값, 일관성, 품질, 따라갈 정도, 단계(강하게/약하게/무시), 용어 후보(파일·횟수).
  - `koux install`: 끝에 현재 저장소에서 `init` 실행, `--no-profile`로 생략. 모델 서버에 닿지 않으면 경고만 하고 설치는 성공.
- [ ] **Step 1: 실패하는 테스트** `tests/test_init_cli.py`
  - `test_write_auto_block_preserves_upper(tmp_path)`: 주석·`tone: b2b`·`terms` 가 있는 파일에 두 번 쓰기 → 위쪽 바이트 동일, 표시줄 하나, 두 번째 값으로 교체, `load_project_config`가 tone=b2b·auto 읽음.
  - `test_write_auto_block_new_file_and_no_marker(tmp_path)`.
  - `test_init_cli_writes_and_profile_does_not(tmp_path, monkeypatch)`: `build_profile`을 가짜로 바꿔 CliRunner로 `init` → 파일 생성, `profile` → 파일 그대로.
  - `test_init_outside_git_with_few_strings(tmp_path)`: 종료 코드 0, `insufficient: true` 기록.
- [ ] **Step 2: 실패 확인** — Run: `uv run pytest tests/test_init_cli.py -q` / Expected: FAIL
- [ ] **Step 3: 구현**
- [ ] **Step 4: 통과 확인** — Run: `uv run pytest -q` / Expected: 전체 통과
- [ ] **Step 5: 커밋** `feat: koux init/profile write an auto block in .koux.yaml`

### Task 4: 훅의 백그라운드 갱신

**Files:**
- Modify: `src/koux/hooks/core.py` (종료 게이트 끝에서 갱신 판단), `src/koux/hooks/worker.py` 또는 새 진입점 `python -m koux.profile <root>`
- Test: `tests/hooks/test_profile_refresh.py`

**Interfaces:**
- Produces: `needs_refresh(cfg: ProjectConfig, string_count: int, today: date) -> bool` — auto 없음, 7일 경과, 문구 수 ±20% 이상이면 True. `spawn_profile(root: Path)`.
- 조건: 종료 게이트가 결과를 낸 뒤, 실행 중인 검수 작업이 없을 때만 띄운다. 문구 수는 `collect_strings`로 센다(LLM 없음).
- [ ] **Step 1: 실패하는 테스트**: `needs_refresh` 경계(6일/7일, 19%/20%), 실행 중 작업이 있으면 `spawn_profile`이 불리지 않음, 없으면 한 번 불림(monkeypatch).
- [ ] **Step 2: 실패 확인** — Run: `uv run pytest tests/hooks/test_profile_refresh.py -q` / Expected: FAIL
- [ ] **Step 3: 구현**
- [ ] **Step 4: 통과 확인** — Run: `uv run pytest -q` / Expected: 전체 통과
- [ ] **Step 5: 커밋** `feat(hooks): refresh the project profile in the background after the stop gate`

### Task 5: 측정

**Files:**
- Create: `eval/conventions/` (가상 저장소 3종과 새 문구 평가셋, 프롬프트를 보지 않은 에이전트가 작성)
- Create: `scripts/eval_conventions.py` 또는 `koux eval --project <dir>` 옵션
- Modify: `docs/superpowers/specs/2026-12-05-project-conventions-design.md` (측정 결과 절)

- [ ] **Step 1:** 에이전트에게 저장소 3종(해요체 일관·품질 좋음 / 합쇼체·해요체 섞임·품질 낮음 / 고유 용어 많음)과 각 30건의 새 문구(기대 출력 포함)를 쓰게 한다. 누출 테스트(`tests/test_evalset.py` 방식)를 넓힌다.
- [ ] **Step 2:** 저장소마다 `koux init` 후 평가: 관례 일치율, 용어 보존율(목표 100%), 과교정, 나쁜 관례를 따른 비율. 실제 저장소(emma, 읽기 전용)에서 프로필 값과 표본 결과도 기록.
- [ ] **Step 3:** 기존 판정 셋(final3, 배치 5) 재측정으로 G1~G6 회귀 확인. 프로필 블록이 있는 경우 호출 p95와 문구당 시간 비교.
- [ ] **Step 4:** 기준값 0.7/0.4를 두 저장소의 f 분포로 확인하고 결과를 설계 문서에 기록, 커밋.
