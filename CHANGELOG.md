# Changelog

이 프로젝트의 주요 변경 이력을 기록합니다.

## [0.1.0] - 2026-12-07

### Added
- **5-Layer 하이브리드 한국어 UX 검수 파이프라인**
  - Layer 1: TSX/JSX/Vue/Svelte/JSON/OpenAPI UI 문자열 및 주변 라벨·섹션 컨텍스트 추출
  - Layer 2: 자리표시자(`{var}`, `${expr}`, HTML/JSX 태그) 무손실 마스킹(`⟦0⟧`) 및 복원 검증
  - Layer 3: 0% FP 결정적 규칙(맞춤법·띄어쓰기·AI체 기호·개발자투 서술어·컴포넌트/톤 계약 우회·프로젝트 `avoid`)
  - Layer 4: 경량 ONNX INT8 게이트(`encoder_v6`, 186 MB, ~10ms CPU, PyTorch 불필요) — `KOUX_GATE_MODEL` → `~/.koux/models/active` → 패키지 내장(`koux/bundled/gate`) 자동 탐색
  - Layer 5: 로컬 LLM 선택적 교정 + `do_not_conflate` 13쌍 의미 왜곡 방지 + 2단 출력(`polished` + `advice`)
- **추론 백엔드**
  - OpenAI 호환 API 백엔드 (`openai_compat`: Ollama, vLLM, 사내 GPU 서버)
  - Apple Silicon 네이티브 MLX 인프로세스 백엔드 (`--backend mlx`, `--mlx-adapter` LoRA 지원)
- **CLI & 에이전트 통합**
  - `koux check`, `koux audit` (`--diff`, `--base`, `--gate-only`, `--format table|json|markdown|github`, `--fail-on-issue`)
  - `koux init`, `koux profile`, `koux doctor` (원커맨드 환경 진단)
  - `koux install` (Claude Code, Codex CLI, Cursor, Gemini CLI, Antigravity 자동 등록)
  - `koux gate status|install|use|remove|score` (로컬·아카이브·HTTPS·프라이빗 `hf://` 지원)
  - `koux serve` (Streamable HTTP / stdio MCP 서버 + `/health` 엔드포인트)
- **배포 & CI/CD**
  - ONNX INT8 내장 단일 배포 wheel 빌더 (`scripts/build_bundled_dist.py`)
  - 프라이빗 Hugging Face Hub 업로더 (`scripts/publish_hf_private.py`, `private=True` 강제)
  - GitHub Actions CI(`.github/workflows/ci.yml`) 및 CPU 전용 PR 린트(`.github/workflows/koux-pr-lint.yml`)
  - 팀 공유 서버용 `Dockerfile` 및 `docker-compose.yml`
  - Apache-2.0 라이선스 확정 및 단위 테스트 481개 통과
