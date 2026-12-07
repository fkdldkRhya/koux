# Contributing to koux

## 개발 환경 원칙 (가상환경 2개 분리)

`koux`는 경량 런타임을 유지하기 위해 **코어 환경**과 **학습·벤치마크 환경**을 엄격히 분리합니다.

| 환경 | 경로 | 포함 패키지 | 용도 |
|---|---|---|---|
| **코어 런타임** | `.venv` | `koux`, `onnxruntime`, `tokenizers`, `numpy`, `pytest` | CLI, MCP 서버, ONNX 게이트 추론, 단위 테스트 (`torch`/`mlx` 금지) |
| **학습·내보내기** | `.private-data/.venv-train` | `torch`, `transformers`, `mlx-lm`, `huggingface_hub` | 게이트 학습, ONNX INT8 양자화, MLX LoRA 학습, HF 업로드 |

```bash
# 코어 개발 환경 설정
uv sync --group dev --extra gate

# 전체 테스트 실행
.venv/bin/pytest -q
```

## 데이터·평가셋 원칙
- **제로 누수(Zero Leakage):** `eval/holdout.jsonl`, `eval/naturalness.jsonl` 문구는 프롬프트나 [src/koux/glossary_default.yaml](src/koux/glossary_default.yaml) 예시에 절대 포함하지 않습니다. `tests/test_evalset.py`가 자동으로 검사합니다.
- **프라이빗 자산 보호:** 채굴 코퍼스·학습 체크포인트·`.onnx` 바이너리·`.env`·`dist/`는 `.gitignore`로 차단되어 있으며 git에 커밋하지 않습니다.

## 배포 아티팩트 빌드
```bash
# ONNX INT8 내장 wheel + 독립 아카이브 빌드
.venv/bin/python scripts/build_bundled_dist.py --gate-dir .private-data/corpus_v2/encoder_v6_onnx

# 프라이빗 Hugging Face Hub 업로드 (private=True 강제)
set -a && source .env && set +a
.private-data/.venv-train/bin/python scripts/publish_hf_private.py \
  --repo-id <owner>/<private-repo> \
  --mlx-adapter .private-data/corpus_v2/rewriter_kanana_8b_v2
```
