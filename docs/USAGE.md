# koux 실전 사용·배포·서빙 가이드

이 문서는 **우리 학습 모델(프라이빗 자산)을 안전하게 관리하면서**, 개인 PC · 팀 공유 서버 · GitHub PR CI에 `koux`를 실제로 설치·서빙·운영하는 전 과정을 단계별로 정리한 가이드입니다.

---

## 1. 먼저 이해하기: 모델 2종과 자산 배포 구조

`koux`가 쓰는 모델은 **2가지 역할**로 나뉩니다.

| 역할 | 모델 | 성격 | 어디서 받아오나? |
|---|---|---|---|
| **Layer 4 게이트** (필터 · ~10ms CPU) | **`encoder_v6` ONNX INT8** (`186 MB`) | **우리 자체 학습 자산** | ① 프라이빗 HF (`fkdldkrhya/koux-gate-encoder-v6`)<br>② 또는 사내 배포용 내장 wheel (`dist/koux-0.1.0-py3-none-any.whl`) |
| **Layer 5 윤문 LLM** (교정 생성) | **`Qwen3-4B` / `Kanana-1.5-8B` / `gemma3:12b`** | 공개 오픈소스 베이스 모델 | Ollama (`ollama pull`) · vLLM · Apple Silicon MLX가 자동 다운로드 |
| *(선택)* **단독 MLX LoRA** | `mlx_adapter/` (`30 MB`) | **우리 자체 학습 자산** | 프라이빗 HF의 `mlx_adapter/` (게이트 없이 단독 LLM으로 쓸 때만 필요) |

### 우리 모델 자산을 안전하게 쓰는 3가지 방식

1. **팀 서버 중앙 서빙 (가장 추천 — 자산 유출 원천 차단)**
   - **우리 학습 모델(`encoder_v6`)과 LLM은 사내/클라우드 서버 1대에만 설치**합니다.
   - 팀원 PC에는 `HF_TOKEN`이나 모델 파일을 배포하지 않고, `koux install --server http://<서버IP>:8000`과 API 키(`KOUX_CLIENT_KEY`)만 나눠줍니다.
2. **내장 wheel 배포 (오프라인 · 폐쇄망 · 1-shot 설치)**
   - `dist/koux-0.1.0-py3-none-any.whl` 안에 `encoder_v6` ONNX INT8이 이미 들어 있습니다.
   - 사내 아티팩트 저장소(Nexus/S3/슬랙)로 wheel만 배포하면 `HF_TOKEN` 없이 설치 즉시 Layer 4 게이트가 자동 활성화됩니다.
3. **프라이빗 Hugging Face 다운로드 (CI 러너 · 권한 있는 개발자)**
   - 읽기 전용 `HF_TOKEN`이 있는 서버/CI/개발자만 `koux gate install hf://fkdldkrhya/koux-gate-encoder-v6`로 내려받습니다.

> **게이트 모델 자동 탐색 순서**
> `KOUX_GATE_MODEL` 환경변수 → `~/.koux/models/active` (`koux gate install`로 설치한 위치) → 패키지 내장(`koux/bundled/gate`).
> 끄고 싶을 때만 `KOUX_GATE_ENABLED=false`를 설정합니다.

---

## 2. 시나리오 A: 사내/클라우드 서버에 팀 공유 서빙하기 (추천)

팀 전체가 **서버 1대의 모델과 게이트를 공유**하는 표준 운영 구성입니다.

```
[팀원 PC: Claude / Codex / Cursor / CLI]
        │  HTTP + Bearer KOUX_CLIENT_KEY  (모델/HF_TOKEN 불필요)
        ▼
[팀 서버: koux serve (:8000)]  ──▶  Layer 3 규칙 + Layer 4 ONNX 게이트(CPU ~10ms)
        │  (게이트 ≥ 0.70 인 문구만 호출)
        ▼
[같은 서버 또는 사내 GPU: Ollama / vLLM (:11434)]  ──▶  Layer 5 LLM 윤문
```

### 방법 A-1. Docker Compose로 서빙 (가장 간단)

#### Step 1. 서버에 LLM 추론 서버 준비 (Ollama 예시)
```bash
# Linux/Mac 서버에 Ollama 설치 후 권장 모델 다운로드
ollama serve &
ollama pull qwen3:4b        # 빠르고 F1 최고 (권장)
# 또는 ollama pull gemma3:12b
```
*(사내 vLLM/OpenAI 호환 서버가 이미 있다면 Step 1은 생략하고 Step 3에서 `KOUX_BASE_URL`만 바꾸면 됩니다.)*

#### Step 2. 서버에 저장소 클론 + 프라이빗 ONNX 게이트 1회 다운로드
```bash
git clone https://github.com/fkdldkRhya/koux.git
cd koux

# 서버의 영속 데이터 디렉터리(./.koux-data)에 우리 프라이빗 게이트 내려받기
mkdir -p .koux-data
docker compose build
docker compose run --rm \
  -e HF_TOKEN="hf_여기에_읽기전용_토큰" \
  koux koux gate install hf://fkdldkrhya/koux-gate-encoder-v6
```
> 게이트는 `./.koux-data/models/active`에 영구 저장되므로, 이후 컨테이너를 재시작할 때는 `HF_TOKEN`을 넘길 필요가 없습니다.

#### Step 3. 팀 서버 기동 및 헬스체크
```bash
# 팀원에게 나눠줄 인증 키(쉼표 구분)를 지정해 백그라운드 실행 (--wait: /health 통과까지 대기)
KOUX_API_KEYS="team-key-alice,team-key-bob" \
KOUX_MODEL="gemma3:12b" \
KOUX_BASE_URL="http://host.docker.internal:11434/v1" \
docker compose up -d --wait

# 정상 기동 확인 (HTTP 200)
curl -fsS http://127.0.0.1:8000/health

# 서버 내부 상태 전체 점검 (ONNX 게이트 + LLM 연결 확인)
docker compose exec koux koux doctor
```

---

### 방법 A-2. Docker 없이 Linux/Mac 서버에 직접 설치해 서빙

```bash
# 1) 설치 (방식 1: 내장 wheel이 있으면 HF_TOKEN 없이 끝)
uv tool install ./koux-0.1.0-py3-none-any.whl --with onnxruntime --with tokenizers --with numpy

# 또는 방식 2: GitHub 소스 + 프라이빗 HF에서 게이트 설치
uv tool install "koux[gate] @ git+https://github.com/fkdldkRhya/koux.git"
HF_TOKEN="hf_xxx" koux gate install hf://fkdldkrhya/koux-gate-encoder-v6

# 2) 상태 확인
koux doctor

# 3) 서버 실행 (운영 시 systemd / pm2 / tmux 등으로 상시 구동)
KOUX_API_KEYS="team-key-1,team-key-2" \
KOUX_BASE_URL="http://127.0.0.1:11434/v1" \
KOUX_MODEL="qwen3:4b" \
KOUX_HOST="0.0.0.0" \
KOUX_PORT="8000" \
koux serve --transport http
```

---

### 방법 A-3. Apple Silicon Mac(Mac mini 등)에서 네이티브 MLX로 팀 서버 서빙 (Docker·Ollama 불필요)

MLX는 Apple Metal GPU를 직접 쓰므로 **Linux Docker 컨테이너 안이 아니라 macOS 호스트에서 바로 실행**합니다. Ollama보다 추론 속도가 훨씬 빠르며, 별도 추론 서버 프로세스를 띄울 필요가 없습니다.

```bash
# 1) MLX + ONNX 게이트 포함 설치 (macOS Apple Silicon)
uv tool install "koux[gate,mlx] @ git+https://github.com/fkdldkRhya/koux.git"
# 또는 저장소 루트에서 로컬 설치: uv pip install -e ".[gate,mlx]"

# 2) 프라이빗 ONNX 게이트 1회 설치 (이미 ~/.koux/models/active에 있으면 생략)
HF_TOKEN="hf_xxx" koux gate install hf://fkdldkrhya/koux-gate-encoder-v6

# 3) 팀 서버 실행 (첫 요청 시 Hugging Face에서 MLX 모델 자동 다운로드)
KOUX_API_KEYS="team-key-1,team-key-2" \
koux serve \
  --backend mlx \
  --model mlx-community/Qwen3-4B-4bit \
  --host 0.0.0.0 \
  --port 8000
```

> - `--model`을 생략하면 기본 MLX 모델(`KYUNGYONG/kanana-1.5-8b-instruct-2505-mlx-4Bit`)이 자동 선택됩니다.
> - 자체 학습 LoRA 어댑터(`mlx_adapter/`)까지 함께 쓰려면 `--mlx-adapter ~/.koux/mlx_lora/mlx_adapter` (또는 환경변수 `KOUX_MLX_ADAPTER_PATH`)를 추가합니다.
> - 백그라운드 상시 실행은 `tmux`나 macOS `launchd`를 권장합니다.

---

### Step 4. 팀원 PC에서 서버에 연결하기 (1분 온보딩)

팀원 PC에는 **LLM도, ONNX 모델도, `HF_TOKEN`도 필요 없습니다.**

```bash
# 1) 경량 코어만 설치
uv tool install "git+https://github.com/fkdldkRhya/koux.git"

# 2) 팀 서버 인증 키 저장 (~/.koux/.env — 저장소 .env가 아니라 홈 디렉터리)
mkdir -p ~/.koux
cat <<'EOF' >> ~/.koux/.env
KOUX_SERVER_URL=http://<팀-서버-IP>:8000
KOUX_CLIENT_KEY=team-key-alice
EOF

# 3) 작업 중인 프론트엔드 프로젝트에 코딩 에이전트(Claude/Codex/Cursor 등) 자동 연결
cd /path/to/my-frontend-project
koux install --server http://<팀-서버-IP>:8000

# 4) 연결 상태 진단
koux doctor
```

---

## 3. 시나리오 B: 내 Mac/PC에서 로컬 단독 사용하기 (서버 없이)

### B-1. 내장 wheel로 한 번에 설치 (가장 간편)
```bash
pip install dist/koux-0.1.0-py3-none-any.whl
pip install onnxruntime tokenizers numpy
koux gate status   # 활성 게이트: 패키지 내장 (bundled) · 유효 확인
```

### B-2. Apple Silicon Mac — 네이티브 MLX로 실행 (Ollama 불필요)
```bash
pip install 'koux[gate,mlx]'
HF_TOKEN="hf_xxx" koux gate install hf://fkdldkrhya/koux-gate-encoder-v6

# 기본 추천 조합: encoder_v6 ONNX 게이트 + Qwen3-4B (또는 Kanana-1.5-8B)
koux check "저장이 성공적으로 완료되었습니다!" --type toast --backend mlx --model mlx-community/Qwen3-4B-4bit
koux audit src/ --backend mlx --model KYUNGYONG/kanana-1.5-8b-instruct-2505-mlx-4Bit
```

*(선택) 프라이빗 HF의 `mlx_adapter/` LoRA 어댑터를 직접 적용하고 싶다면:*
```bash
# HF에서 mlx_adapter 폴더만 내려받은 뒤 --mlx-adapter 로 지정
HF_TOKEN="hf_xxx" hf download fkdldkrhya/koux-gate-encoder-v6 --include "mlx_adapter/*" --local-dir ~/.koux/mlx_lora
koux check "이 줄을 뺍니다" --type button --backend mlx --mlx-adapter ~/.koux/mlx_lora/mlx_adapter
```

### B-3. Ollama로 실행 (Mac / Linux / Windows 공통)
```bash
ollama serve &
ollama pull qwen3:4b
KOUX_MODEL=qwen3:4b koux check "당신의 계정이 삭제되었습니다" --type toast
KOUX_MODEL=qwen3:4b koux audit --diff --advise
```

---

## 4. 시나리오 C: 다른 사내 리포지토리에 PR 자동 린트 붙이기

GPU·LLM 없이 **GitHub Actions CPU 러너에서 1초 내외로 PR 한국어 UX 린트**를 돌립니다.

1. 대상 GitHub 저장소의 **Settings → Secrets and variables → Actions**에 아래 두 값을 추가합니다.
   - **Secret**: `HF_TOKEN` (프라이빗 모델 읽기 권한 토큰)
   - **Variable**: `KOUX_PRIVATE_GATE_REPO` = `fkdldkrhya/koux-gate-encoder-v6`
   *(프라이빗 게이트를 안 써도 Layer 3 규칙 + `.koux.yaml` 금지어 린트는 토큰 없이 동작합니다.)*

2. 대상 저장소에 `.github/workflows/koux-pr-lint.yml`을 추가합니다:
```yaml
name: Korean UX Lint (koux)

on:
  pull_request:
    types: [opened, synchronize, reopened]

permissions:
  contents: read

jobs:
  ux-lint:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 0

      - uses: astral-sh/setup-uv@v5
      - run: uv python install 3.12

      # 프라이빗 koux 저장소 설치 (GitHub PAT 또는 사내 배포 wheel 사용)
      - name: Install koux
        run: uv tool install "koux[gate] @ git+https://x-access-token:${{ secrets.KOUX_REPO_TOKEN }}@github.com/fkdldkRhya/koux.git"

      - name: Fetch private ONNX gate (optional)
        env:
          HF_TOKEN: ${{ secrets.HF_TOKEN }}
          KOUX_PRIVATE_GATE_REPO: ${{ vars.KOUX_PRIVATE_GATE_REPO }}
        run: |
          if [ -n "${KOUX_PRIVATE_GATE_REPO:-}" ] && [ -n "${HF_TOKEN:-}" ]; then
            koux gate install "hf://${KOUX_PRIVATE_GATE_REPO}"
          fi

      - name: Lint PR Korean UI Copy (CPU only)
        env:
          BASE_REF: ${{ github.base_ref }}
        run: |
          # 이슈 발견 시 PR 실패시키려면 --fail-on-issue 추가
          koux audit --diff --base "origin/${BASE_REF}" --gate-only --format github
          koux audit --diff --base "origin/${BASE_REF}" --gate-only --format markdown >> "$GITHUB_STEP_SUMMARY"
```

---

## 5. 프로젝트별 커스터마이징 (`.koux.yaml` · `koux init`)

### 자동 프로파일 생성 (`koux init` / `koux profile`)
기존 코드베이스의 말투·종결어미·고유 용어를 자동 분석해 `.koux.yaml`을 만들어 줍니다.

```bash
cd /path/to/my-frontend
koux profile    # 파일은 안 바꾸고 현재 저장소 문구 관례·품질 점수만 미리 보기
koux init       # .koux.yaml의 auto: 블록 생성 (위쪽 수동 설정은 그대로 보존)
```

### 수동 설정 핵심 항목 ([`.koux.yaml.example`](../.koux.yaml.example) 참고)
- `tone`: `friendly` (해요체) | `b2b` (단정체) | `formal` (합쇼체)
- `product`: 제품·도메인 한 줄 설명
- `terms`: 절대 다른 말로 바꾸지 말아야 할 브랜드·고유 용어
- `avoid`: 프로젝트 금지어 → 표준 대체어 (`유저: 사용자`) — `--gate-only`에서도 100% 결정적으로 탐지
- `concepts`: 모호한 도메인 용어 → 실제 비즈니스 의미 (`--advise` 2단 UX 추천 정확도 향상)
- **특정 줄 무시**: 코드 해당 줄 또는 바로 윗줄에 `// koux-ignore` 주석 추가

---

## 6. 전체 CLI 명령어 치트시트

| 명령 | 설명 |
|---|---|
| `koux doctor [--json]` | ONNX 런타임·게이트·LLM 백엔드·팀 서버·`.koux.yaml`·에이전트 일괄 진단 |
| `koux check "<문구>" [-t button\|toast\|error\|...] [--tone ...] [--advise]` | 문구 1건 즉시 윤문 |
| `koux audit [경로] [--diff] [--base origin/main]` | 파일·폴더 또는 git/PR 변경분 일괄 검수 |
| `koux audit --gate-only [--format table\|json\|markdown\|github] [--fail-on-issue]` | LLM 없이 CPU 전용 고속 린트 (CI/PR용) |
| `koux init` / `koux profile` | 저장소 문구 관례 분석 및 `.koux.yaml` 자동 생성 |
| `koux install [claude\|codex\|cursor\|gemini\|antigravity] [--server URL]` | 코딩 에이전트에 MCP·훅·규칙 자동 병합 등록 (`.koux.bak` 백업) |
| `koux serve [--transport http\|stdio] [--host 0.0.0.0] [--port 8000]` | MCP + HTTP 헬스체크(`/health`) 서버 실행 |
| `koux gate status [--json]` | 활성 게이트 출처(`config`/`installed`/`bundled`) 및 ONNX 런타임 상태 확인 |
| `koux gate install <경로\|tar.gz\|https\|hf://owner/repo> [--sha256 ...] [--token ...]` | ONNX 게이트 번들 설치 및 활성화 |
| `koux gate use <이름>` / `koux gate remove [이름\|--all]` | 설치된 게이트 버전 전환 / 삭제 |
| `koux gate score "<문구>" [-t ...] [--tone ...]` | 단건 문구의 Layer 3·우회·Layer 4 확률 점수 및 라우팅 판정 즉시 확인 |
| `koux eval <jsonl> [--auto] [--batch 5]` | 평가셋 실행 및 품질 지표(과교정·재현율·지연) 측정 |
| `koux version` | 버전 출력 |

---

## 7. 트러블슈팅 & FAQ

- **`koux doctor`에서 추론 백엔드 `WARN`이 떠요**
  - 로컬 Ollama가 꺼져 있거나(`ollama serve`), 설정된 `KOUX_MODEL`이 아직 `ollama pull` 되지 않은 상태입니다.
  - LLM 없이 린트만 돌리려면 `koux audit --gate-only`를 그대로 쓰면 됩니다.
- **과교정이 조금 많아 보이거나 반대로 놓치는 문구가 있어요**
  - `KOUX_GATE_THRESHOLD` 기본값은 `0.70`입니다. 보수적으로(과교정 최소화) 쓰려면 `0.75~0.80`, 더 꼼꼼히 잡으려면 `0.60~0.65`로 조절하세요.
  - 특정 사내 용어가 계속 수정된다면 `.koux.yaml`의 `terms:`에 등록하세요.
- **Codex CLI에서 훅이 바로 안 돌아요**
  - `koux install codex` 후 Codex CLI 안에서 `/hooks`를 실행해 `koux` 훅을 1회 신뢰 승인해야 합니다.
- **팀 서버가 잠깐 내려가면 코딩 에이전트 작업이 막히나요?**
  - 아니요. 모든 에이전트 훅은 **fail-open** 설계라 서버 장애·타임아웃 시에도 코딩 작업을 절대 막지 않습니다.
