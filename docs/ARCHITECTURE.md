# koux 제품 방향성 및 아키텍처 (Single Source of Truth)

이 문서는 `koux`가 지향하는 제품 구조, 모델·데이터 전략, 공개/비공개 경계의 단일 기준입니다.

---

## 1. 제품 포지셔닝: Open-Core 한국어 UX 라이팅 하네스

`koux`는 **"로컬 무료 클라이언트(오픈 하네스) + 연결형/온프레미스 핵심 자산"** 구조로 설계합니다.

| 계층 | 포함 요소 | 배포 방식 |
|---|---|---|
| **무료 로컬 하네스 (이 저장소)** | 코드 문구 추출, 노출면 분류, 자리표시자 마스킹(`⟦0⟧`), 결정적 가드/규칙, MCP·훅·`koux audit` CLI, 범용 OpenAI 호환 백엔드(Ollama 등) | 오픈소스 로컬 실행 (원본 소스코드 유출 0%) |
| **핵심 자산 (비공개 연결 / 폐쇄망 컨테이너)** | 검수된 한국어 UX 교정 코퍼스, 초경량 인코더 탐지기(100M~350M), 산업별 도메인 룰팩·용어집, 전용 최소편집 리라이터(MIT/Apache-2.0 베이스), 팀 수락/거절 피드백 동기화 | SaaS API 연결 또는 사내 GPU/CPU 온프레미스 Docker 컨테이너 |

> **보안 원칙:** 연결형 API를 사용할 때도 원본 소스코드 파일 전체를 보내지 않고, 로컬에서 추출·마스킹된 UI 문구(`⟦0⟧`)와 최소 메타데이터만 전송합니다.

---

## 2. 5계층 하네스 아키텍처

모델이 교체되더라도 1·2·3·5계층은 제품 뼈대로 유지되며, **4계층(판정·재작성 엔진)만 진화·교체**됩니다.

```
[1] 코드 추출 · 노출면 · 컨텍스트 압축   src/koux/hooks/extract.py, profile.py, prompt.py
[2] 자리표시자 마스킹 · 무손실 검증      src/koux/placeholders.py
[3] 결정적 규칙 · 가드 · 도메인 advice   src/koux/naturalness.py, engine.py
[4] 판정 · 재작성 백엔드 (교체 슬롯)     src/koux/adapters/, engine.py
    ├─ 현재(기본): 로컬 OpenAI 호환 sLM (Ollama gemma3:12b 등)
    └─ 목표(복합 구조): ① 초경량 양방향 인코더 탐지기(100M~350M)
                      → ② 도메인 컨텍스트 결합
                      → ③ 최소편집 리라이터 (호스트 에이전트 또는 경량 전용 모델 1종)
[5] 제품 인터페이스                      src/koux/cli.py, hooks/, server/
```

---

## 3. 모델·데이터 전략 및 검증 원칙

### 3.1 왜 복합 구조(인코더 탐지기 + 경량 리라이터)인가
- 단일 자기회귀 디코더 LLM은 멀쩡한 문장도 토큰을 다시 생성하므로 **과교정(25~35%)**과 **느린 지연(문구당 3~6초)**이 구조적으로 발생합니다.
- 양방향 인코더 탐지기는 확률 문턱값으로 과교정을 제어하고, 정상 문구를 CPU ~10ms에 걸러낼 수 있습니다.
- 단, **도입 전 필수 기준선 검증:** 현재 `naturalness.py` 규칙만으로 `eval/naturalness.jsonl`에서 15/21(오탐 0/26)을 잡고 있으므로, 인코더는 반드시 **"규칙 단독" 기준선을 번역투·문맥 의존 구간에서 유의하게 넘을 때만** 채택하며, 초기에는 하드 게이트가 아닌 **`verify` 거부권 / 3구간(자동 수정·LLM 검토·유지)**으로 검증합니다. (학술 배경: [docs/research/2026-12-04-koux-architecture-efficiency.md](research/2026-12-04-koux-architecture-efficiency.md))

### 3.2 상업용 베이스 모델 라이선스 기준
- 상업 배포·온프레미스 컨테이너에 들어갈 전용 모델은 **MIT / Apache-2.0** 베이스만 사용합니다 (`SKT A.X 4.0 Light 7B`, `Kakao Kanana 1.5 8B`, `KT Mi:dm 2.0 11.5B`, `Qwen2.5/3` 등).
- 비상업·제한 라이선스(`EXAONE 3.5/4.0`, `HyperCLOVA X SEED`, `Kanana 2`, `SOLAR-10.7B-Instruct`)는 상업 코어 베이스에서 제외합니다.

### 3.3 코퍼스 채굴·라벨링 원칙 (`eval/corpus/mine_pre_ai.py`)
1. **공개/비공개 분리:** 이 저장소에는 채굴 스크립트와 공식 평가셋(`eval/holdout.jsonl`, `eval/naturalness.jsonl`)만 두고, 채굴 데이터·클론은 gitignore된 `.private-data/`(또는 외부 비공개 경로)에만 보관합니다.
2. **Pre-AI 이중 시점 컷오프:** `author_date(%as)`와 `commit_date(%cs)` 모두 컷오프(`2023-06-30`, 엄격 `2022-11-30`) 이전 커밋만 Pre-AI 코퍼스에 포함합니다.
3. **커밋 시점 SPDX 확인:** GitHub 메타데이터가 아니라 커밋 트리의 `LICENSE` 파일에서 `MIT`/`Apache-2.0`를 직접 검증합니다.
4. **AI 컨트리뷰터·자동화 필터:** AI 작성자/트레일러/메시지/AI 설정파일(`CLAUDE.md`, `AGENTS.md`, `.cursorrules` 등) 도입 시점 + 구조 신호(`locales_touched >= 3`, `keys_changed > 50`)로 분류하며, AI 작성 커밋은 삭제 대신 `author_class`로 별도 트랙 보존이 가능합니다.
5. **의미 보존 & `keep` 위생:** i18n은 키 경로 정렬 + 영어 원문 동시 변경(`en_before != en_after`) 제외. 손댄 적 없는 문자열은 절대 `keep`으로 쓰지 않고 `unknown`으로 격리하며, 사람이 수정해 컷오프까지 살아남은 `after`만 `survived_after`로 기록합니다.
6. **도메인 스키마 예약:** 모든 데이터에 `domain: "ui"`를 부여합니다. 1단계는 `ui` 도메인 완성에 집중하고, 검증 후 실용·공적 문서(`report`, `resume`, `paper` — 창작 문학 제외)로 확장합니다.

---

## 4. 공식 평가 기준선

- `eval/holdout.jsonl` (65건): 일반 UI 톤·과교정 측정
- `eval/naturalness.jsonl` (47건): 번역투·AI체 기호·개발자투 측정
- 합격 목표: 변수/태그 누락 `0건`, JSON 실패 `≤ 2%`, 과교정 `≤ 10%`, 재현율 `≥ 85%`, 문구당 `≤ 4.0s`.
