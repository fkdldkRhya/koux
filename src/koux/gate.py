"""Layer 4 인코더 게이트: 경량 한국어 판별기로 자연스러운 문구의 불필요한 LLM 호출을 줄인다.

`torch`/`transformers`는 코어 런타임의 필수 의존성이 아니므로 `EncoderGate` 생성 시에만 지연 임포트한다.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol, Sequence


def format_gate_input(text: str, component_type: str | None = None) -> str:
    """학습(train_encoder.py)과 동일한 `[ui:<component>] <text>` 입력 형식을 만든다."""
    comp = (component_type or "general").strip().lower()
    if not comp or comp == "auto":
        comp = "general"
    return f"[ui:{comp}] {text.strip()}"


class CopyGate(Protocol):
    """문구 배치에 대해 어색함 확률(0.0~1.0)을 매기는 게이트 인터페이스."""

    def score_batch(self, items: Sequence[tuple[str, str | None]]) -> list[float]:
        """`(text, component_type)` 목록의 어색함 확률 `[0.0, 1.0]`을 반환한다."""
        ...


class EncoderGate:
    """로컬 HuggingFace 시퀀스 분류 체크포인트(예: KoELECTRA) 기반 Layer 4 게이트."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: str | None = None,
        max_len: int | None = None,
        batch_size: int = 32,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "EncoderGate를 사용하려면 torch와 transformers가 필요합니다 "
                "(예: `pip install torch transformers`)."
            ) from exc

        path = Path(model_dir)
        if not path.exists():
            raise FileNotFoundError(f"게이트 모델 경로를 찾을 수 없습니다: {path}")
        if not (path / "config.json").is_file() and (path / "best_model" / "config.json").is_file():
            path = path / "best_model"

        self._torch = torch
        self.model_dir = path
        self.batch_size = max(1, batch_size)

        meta_max_len = 160
        for meta_path in (path / "meta.json", path.parent / "comparison_report.json"):
            if not meta_path.is_file():
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(meta, dict):
                    val = meta.get("max_len") or (meta.get("config") or {}).get("max_len")
                    if isinstance(val, int):
                        meta_max_len = val
                        break
            except (OSError, ValueError):
                pass
        self.max_len = max_len or meta_max_len

        if device is None:
            if torch.backends.mps.is_available():
                device = "mps"
            elif torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(str(path))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(path))
        self.model.to(self.device)
        self.model.eval()

    def score_batch(self, items: Sequence[tuple[str, str | None]]) -> list[float]:
        if not items:
            return []
        torch = self._torch
        texts = [format_gate_input(text, comp) for text, comp in items]
        probs: list[float] = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                chunk = texts[i : i + self.batch_size]
                enc = self.tokenizer(
                    chunk,
                    truncation=True,
                    max_length=self.max_len,
                    padding=True,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                logits = self.model(**enc).logits
                p1 = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().tolist()
                probs.extend(float(p) for p in p1)
        return probs
