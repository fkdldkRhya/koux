# koux 제품 방향성 및 아키텍처 (Single Source of Truth)

이 문서는 `koux`가 지향하는 제품 구조, 모델·데이터 전략, 공개/비공개 경계 및 검증 기준선의 단일 기준입니다.

---

## 1. 제품 포지셔닝: Open-Core 한국어 UX 품질 게이트 하네스

`koux`는 **“로컬 무료 클라이언트(오픈 하네스) + 내장/프라이빗 핵심 모델 자산”** 구조로 설계합니다.

| 계층 | 포함 요소 | 배포 방식 |
|---|---|---|
| **오픈 로컬 하네스 (이 저장소)** | 코드 문구 추출, 노출면 분류, 자리표시자 마스킹(`⟦0⟧`), Layer 3 결정적 규칙·가드·도메인 advice, ONNX 게이트 런타임, 네이티브 MLX·OpenAI 호환 어댑터, MCP·훅·`koux audit`(`--gate-only`)·`koux doctor` CLI | Apache-2.0 로컬 실행 (소스코드 외부 유출 0%) |
| **핵심 모델 자산 (패키지 내장 / 프라이빗 HF)** | Pre-2023 MIT/Apache-2.0 기반 검수 코퍼스, Layer 4 `encoder_v6` ONNX INT8 게이트(`186.55 MB`), 선택적 MLX QLoRA 어댑터(`20 MB`) | 내장 wheel (`koux/bundled/gate`), 프라이빗 Hugging Face Hub (`hf://`), 사내 Docker 서버 |

> **보안 원칙:** 팀 공유 서버(`koux serve`)를 사용할 때도 원본 소스코드 파일 전체를 보내지 않고, 로컬에서 추출·마스킹된 UI 문구(`⟦0⟧`)와 최소 메타데이터만 전송합니다.

---

## 2. 5계층 하네스 아키텍처

모델이 교체되더라도 1·2·3·5계층은 제품 뼈대로 유지되며, **4계층(게이트 + 리라이터 슬롯)**만 진화·교체됩니다.

```
[1] 코드 추출 · 노출면 · 컨텍스트 압축   src/koux/hooks/extract.py, gitscan.py, profile.py, prompt.py
[2] 자리표시자 마스킹 · 무손실 검증      src/koux/placeholders.py
[3] 결정적 규칙 · 가드 · 도메인 advice   src/koux/naturalness.py, engine.py
[4] 판정 · 재작성 백엔드 (분리 아키텍처) src/koux/gate.py, gate_store.py, adapters/
    ├─ Layer 4a 게이트 (CPU ONNX INT8): KoELECTRA encoder_v6 (임계값 0.70, ~10-20ms/문구)
    │     └─ 탐색 순서: KOUX_GATE_MODEL → ~/.koux/models/active → 패키지 내장(koux/bundled/gate)
    └─ Layer 4b 리라이터 (게이트 통과 문구만 호출):
          ├─ Apple Silicon MLX: Kanana-1.5-8B-4bit (기본·품질 1위) / Qwen3-4B-4bit (초고속)
          ├─ 로컬/사내 OpenAI 호환 서버: Ollama / vLLM (`--backend openai_compat`)
          └─ CPU-only CI 모드 (`--gate-only`): LLM 없이 Layer 3 + Layer 4a만으로 고속 린트
[5] 제품 인터페이스                      src/koux/cli.py, hooks/, server/, .github/workflows/
```

---

## 3. 모델·데이터 전략 및 검증 결과

### 3.1 분리 아키텍처(인코더 게이트 + 베이스 리라이터)의 실증적 우위
- 단일 디코더 LLM은 멀쩡한 문구도 다시 생성해 **과교정 `25~50%`**와 **느린 지연(`2.3~4.3s/문구`)**이 발생합니다.
- `encoder_v6` ONNX INT8 게이트가 정상 문구의 ~95%를 CPU에서 차단하고 결함 의심 문구만 리라이터로 넘기면 **과교정이 `3.4~4.5%`로 급감**하고 속도가 최대 **4배** 빨라집니다.
- **분리 법칙:** 게이트 뒤에서는 보수적 LoRA보다 재현율이 높은 베이스 모델(`Kanana-1.5-8B` 또는 `Qwen3-4B`)이 더 높은 통합 F1을 달성하며, 게이트 없는 단일 모델 모드에서는 RFT QLoRA(`Kanana QLoRA v2`, 과교정 `9.0%`)가 가장 균형 잡혀 있습니다.

### 3.2 미공개 3종 제로-리키지 벤치마크 (`n=167`: Holdout 65 + Naturalness 47 + Real UI 55)
| 스택 (100% Apache-2.0 / MIT) | Holdout F1 | Naturalness F1 | Real UI 55 F1 | 통합 F1 | 과교정 | 속도 |
|---|---:|---:|---:|---:|---:|---:|
| **`encoder_v6@0.70 + Qwen3-4B (MLX)`** | **0.984** | 0.927 | **0.783** | **0.907** | 4.5% | **1.08s/it** |
| **`encoder_v6@0.70 + Kanana-1.5-8B (MLX)`** *(품질 추천)* | **0.984** | **0.976** | 0.698 | **0.898** | **3.4%** | 1.73s/it |
| `encoder_v5@0.60 + Kanana-1.5-8B (MLX)` *(이전 버전)* | 0.969 | 1.000 | 0.471 | 0.857 | 2.2% | 1.36s/it |
| `Kanana-1.5-8B QLoRA v2` *(단독, 게이트 없음)* | 0.852 | 0.923 | 0.682 | 0.814 | 9.0% | 2.50s/it |
| `gemma3:12b` *(단독, `verify=True`, 초기 기준선)* | 0.853 | 0.824 | 0.607 | 0.761 | 25.8% | 4.33s/it |

### 3.3 상업용 베이스 모델 라이선스 & 데이터 위생 원칙
- 상업 배포·온프레미스 컨테이너에 들어갈 모델은 **MIT / Apache-2.0** 베이스만 사용합니다 (`monologg/koelectra-base-v3-discriminator`, `Kanana-1.5-8B`, `Qwen3-4B` 등).
- 비상업·제한 라이선스(`EXAONE`, `HyperCLOVA X SEED`, `Kanana 2`, `SOLAR-10.7B-Instruct`)는 제외합니다.
- 학습 데이터(`eval/corpus/mine_pre_ai.py`, `synth_minimal_pairs.py`, `build_v6_pairs.py`)는 **Pre-2023 MIT/Apache-2.0 커밋**만 채굴하며, 모든 평가셋(`holdout.jsonl`, `naturalness.jsonl`, `real_ui_sample_55.jsonl`, `baseline/test.jsonl`)과 저장소·문구 중복 **0건**을 코드로 강제 검증합니다.
- 모든 원본 코퍼스·체크포인트·어댑터는 gitignore된 `.private-data/`와 프라이빗 Hugging Face 저장소(`private=True` 강제)에만 보관합니다.
