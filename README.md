<p align="center">
  <img src="docs/assets/logo.png" alt="koux logo" width="112" height="112" />
</p>

<h1 align="center">koux</h1>

<p align="center">
  <strong>로컬 우선(Local-First) 한국어 UX 라이팅 하네스</strong><br/>
  코딩 에이전트(Claude Code · Codex · Cursor · Gemini CLI · Antigravity)와 개발자가 만드는 화면의 한국어 UI 문구를<br/>
  과교정 없이 자연스럽고 도메인에 맞게 다듬습니다.
</p>

<p align="center">
  <img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white" />
  <img alt="License Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-8B5CF6" />
  <img alt="Unseen F1 0.907" src="https://img.shields.io/badge/unseen_F1-0.907-10B981" />
  <img alt="Holdout Overcorrection 0%" src="https://img.shields.io/badge/holdout_overcorrection-0%25-10B981" />
  <img alt="Tests 503 passed" src="https://img.shields.io/badge/tests-503_passed-22C55E" />
</p>

<p align="center">
  <a href="docs/USAGE.md"><strong>실전 사용·서빙 가이드 (USAGE)</strong></a> ·
  <a href="docs/ARCHITECTURE.md">아키텍처 &amp; 벤치마크</a> ·
  <a href=".koux.yaml.example">설정 템플릿 (.koux.yaml)</a> ·
  <a href="CHANGELOG.md">변경 이력</a>
</p>

---

## 파이프라인 개요

<p align="center">
  <img src="docs/assets/pipeline.svg" alt="koux 5-Layer Hybrid Pipeline" width="100%" />
</p>

- **추출·컨텍스트 엔진 (Layer 1–2):** TSX/JSX/Vue/Svelte/`ko.json`/OpenAPI에서 UI 문구·컴포넌트·주변 라벨을 추출하고, `{var}`, `${expr}`, 태그를 `⟦0⟧` 자리표시자로 무손실 보호합니다.
- **결정적 가드 & 경량 ONNX 게이트 (Layer 3–4):** `0% FP` 맞춤법·띄어쓰기·AI체·금지어 규칙과 자체 학습 **`encoder_v6` ONNX INT8 게이트(`186 MB`, `~10ms CPU`, PyTorch 불필요)** 가 자연스러운 문구를 즉시 통과시켜 LLM 비용과 과교정을 차단합니다.
- **로컬 LLM 2단 출력 & 의미 보존 (Layer 5):** 문제가 의심되는 문구만 로컬·사내 LLM(Apple Silicon **MLX** / **Ollama** / **vLLM**)으로 윤문하며, `do_not_conflate` 13쌍(보관↔삭제 등) 의미 왜곡 차단 + **안전 교정(`polished`) + 비즈니스 맥락 UX 추천(`advice`)** 을 제공합니다.

---

## 빠른 시작

> 팀 서버 서빙, 우리 프라이빗 학습 모델 배포, 타 리포지토리 CI 연동 등 전체 단계별 가이드는 **[docs/USAGE.md](docs/USAGE.md)** 를 참고하세요.

```bash
# 1) 설치 (코어 + 경량 ONNX 런타임)
uv tool install '.[gate]'

# 2) 프라이빗 ONNX 게이트 설치 (내장 wheel 배포 시 생략 가능)
HF_TOKEN=hf_xxx koux gate install hf://fkdldkrhya/koux-gate-encoder-v6

# 3) 환경 원커맨드 진단
koux doctor

# 4) 로컬 검수 (Ollama 또는 Apple Silicon --backend mlx)
ollama serve & && ollama pull qwen3:4b
KOUX_MODEL=qwen3:4b koux check "이 줄을 뺍니다" --type button
KOUX_MODEL=qwen3:4b koux audit src/
KOUX_MODEL=qwen3:4b koux audit --diff --advise
```

---

## CI / PR 자동 린트 (LLM 없이 CPU 전용)

GPU나 LLM 서버 없이 Layer 3 규칙 · 프로젝트 `avoid` 금지어 · Layer 4 ONNX 게이트만으로 PR 변경분을 1초 내외로 린트합니다.

```bash
# GitHub Actions 인라인 어노테이션 + 이슈 발견 시 실패(exit 1)
koux audit --diff --base origin/main --gate-only --format github --fail-on-issue

# PR 코멘트 / $GITHUB_STEP_SUMMARY 용 Markdown 리포트
koux audit --diff --base origin/main --gate-only --format markdown
```

저장소에 기본 워크플로 [`.github/workflows/ci.yml`](.github/workflows/ci.yml)과 [`.github/workflows/koux-pr-lint.yml`](.github/workflows/koux-pr-lint.yml)이 포함되어 있습니다.

---

## 코딩 에이전트 연결

```bash
cd my-frontend
koux init                    # 저장소 문구 관례 자동 분석 → .koux.yaml 생성
koux install                 # 감지된 에이전트에 MCP·훅·규칙 자동 등록 (.koux.bak 백업)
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

서버 장애나 타임아웃 시에도 에이전트 작업을 막지 않습니다(**fail-open**).

---

## 팀 / 온프레미스 서버 서빙

**우리 학습 모델(`encoder_v6`)과 LLM을 서버 1대에만 두고**, 팀원 PC에는 `KOUX_CLIENT_KEY`만 배포해 자산을 보호할 수 있습니다. (전체 절차는 [docs/USAGE.md#2-시나리오-a-사내클라우드-서버에-팀-공유-서빙하기-추천](docs/USAGE.md#2-시나리오-a-사내클라우드-서버에-팀-공유-서빙하기-추천) 참고)

```bash
# 1) 서버에 프라이빗 ONNX 게이트 1회 설치
docker compose build
docker compose run --rm -e HF_TOKEN=hf_xxx koux \
  koux gate install hf://fkdldkrhya/koux-gate-encoder-v6

# 2) 팀 서버 기동 (--wait: /health 준비될 때까지 대기 후 완료)
KOUX_API_KEYS=키1,키2 KOUX_MODEL=gemma3:12b docker compose up -d --wait
curl -fsS http://127.0.0.1:8000/health
```

- MCP 엔드포인트: `http://<호스트>:8000/mcp` (`Authorization: Bearer <키>`)
- 헬스체크: `GET http://<호스트>:8000/health`

---

## 프로젝트 설정 `.koux.yaml`

전체 예시 파일은 [`.koux.yaml.example`](.koux.yaml.example)을 복사해 바로 시작할 수 있습니다.

```yaml
tone: b2b                 # friendly(해요체) | b2b(단정체) | formal(합쇼체)
product: "B2B SaaS 협업 워크스페이스"
terms: ["워크스페이스"]
avoid:
  유저: 사용자
concepts:
  시트: "유료 좌석(멤버 수) — 결제 화면에서는 '멤버 수'로 풀어 쓰기"
exclude: ["legacy/**"]
include: ["**/*.mdx"]
```

의도한 문구는 해당 줄이나 바로 윗줄에 `// koux-ignore` 주석을 달아 제외할 수 있습니다.

---

## Layer 4 ONNX 게이트 · 모델 내장 배포 · Apple Silicon MLX

게이트 모델 탐색 우선순위는 `KOUX_GATE_MODEL` → `~/.koux/models/active` → **패키지 내장(`koux/bundled/gate`)** 순입니다.

```bash
# 1) ONNX INT8 게이트가 내장된 단일 배포 wheel + .tar.gz 빌드
.venv/bin/python scripts/build_bundled_dist.py --gate-dir .private-data/corpus_v2/encoder_v6_onnx

# 2) 프라이빗 Hugging Face 모델 저장소 업로드 (private=True 강제)
HF_TOKEN=hf_xxx .private-data/.venv-train/bin/python scripts/publish_hf_private.py \
  --repo-id <owner>/<private-repo> \
  --mlx-adapter .private-data/corpus_v2/rewriter_kanana_8b_v2

# 3) Apple Silicon Mac — Docker·Ollama 없이 MLX 인프로세스 실행 & 팀 서버 서빙
uv tool install "koux[gate,mlx] @ git+https://github.com/fkdldkRhya/koux.git"
koux check "비밀번호가 성공적으로 변경되었습니다!" --type toast --backend mlx

# Apple Silicon Mac(Mac mini 등)에서 네이티브 MLX 팀 서버로 바로 서빙 (Metal GPU 직접 가속)
KOUX_API_KEYS=키1,키2 koux serve --backend mlx --model mlx-community/Qwen3-4B-4bit --host 0.0.0.0 --port 8000
# (선택) 자체 학습 LoRA 어댑터 적용 시: --mlx-adapter ~/.koux/mlx_lora/mlx_adapter
```

---

## 주요 환경변수

| 키 | 기본값 | 설명 |
|---|---|---|
| `KOUX_BACKEND` | `openai_compat` | 추론 백엔드 (`openai_compat` · `mlx`) |
| `KOUX_BASE_URL` | `http://localhost:11434/v1` | OpenAI 호환 추론 서버 (`openai_compat`) |
| `KOUX_MODEL` | `gemma3:12b` | 모델 태그 또는 HF MLX repo (`mlx` 기본: `Kanana-1.5-8B-4bit`) |
| `KOUX_MLX_ADAPTER_PATH` | (없음) | `backend=mlx`일 때 적용할 로컬 LoRA 어댑터 디렉터리 |
| `KOUX_DEFAULT_TONE` | `friendly` | 기본 톤 (`friendly` · `b2b` · `formal`) |
| `KOUX_GATE_ENABLED` | `true` | `false`면 내장·설치 게이트를 건너뛰고 LLM 직접 호출 |
| `KOUX_ALLOW_EXTERNAL` | `false` | `KOUX_BASE_URL`이 이 기기·사내망 밖(예: 클라우드 모델의 OpenAI 호환 주소)일 때 `true`여야 문구를 보냅니다. 게이트를 통과한 화면 문구와 프로젝트 규칙만 전송되고 코드는 전송되지 않습니다. `KOUX_API_BASE_KEY`에 키를 넣습니다 |
| `KOUX_GATE_MODEL` | (자동/`installed`/`bundled`) | Layer 4 ONNX/PyTorch 게이트 모델 경로 |
| `KOUX_GATE_THRESHOLD` | `0.70` | 게이트 확률 임계값 (미만은 LLM 스킵) |
| `KOUX_API_KEYS` | (없음) | 쉼표로 구분한 팀 서버 인증 키 |
| `KOUX_SERVER_URL` / `KOUX_CLIENT_KEY` | (없음) | 훅이 연결할 팀/원격 서버 |
| `KOUX_VERIFY` / `KOUX_VERIFY_MIN_SIMILARITY` | `true` / `0.8` | 과교정 되돌림 검증 설정 |
| `KOUX_LOG_LEVEL` / `KOUX_LOG_FILE` | `info` / (없음) | 로그 레벨 및 JSONL 기록 |

환경변수는 `~/.koux/.env`에 둘 수 있으며, 보안상 작업 중인 저장소의 `.env`는 읽지 않습니다.

---

## 평가 및 개발

```bash
koux eval eval/holdout.jsonl --auto --batch 5
koux eval eval/naturalness.jsonl --batch 5
```

- 공식 평가셋은 프롬프트 예시와 겹치지 않는지 `pytest`로 자동 검사합니다 (`eval/holdout.jsonl`, `eval/naturalness.jsonl`).
- 개발 환경 및 기여 가이드는 [CONTRIBUTING.md](CONTRIBUTING.md), 코퍼스 채굴 파이프라인은 [eval/corpus/README.md](eval/corpus/README.md)를 참고하세요.

---

## 라이선스

이 프로젝트는 **[Apache License 2.0](LICENSE)** 으로 배포됩니다. 저작권 고지 및 출처 표기는 [NOTICE](NOTICE)를 참고하세요.

