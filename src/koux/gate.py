"""Layer 4 인코더 게이트: 경량 한국어 판별기로 자연스러운 문구의 불필요한 LLM 호출을 줄인다.

ONNX Runtime(`OnnxEncoderGate`) 경로는 `torch`/`transformers` 없이 `onnxruntime` + `tokenizers` + `numpy`만으로
동작한다(`pip install 'koux[gate]'`). PyTorch 체크포인트 디렉터리가 주어지면 `EncoderGate`로 폴백한다.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Protocol, Sequence

from koux.types import ComponentType, Tone

_CASUAL_END = re.compile(r"(?:해요|어요|아요|예요|이에요|네요|군요|할까요|볼까요|줄까요|세요)[.!?]?$")
_EMOJI_OR_CASUAL_B2B = re.compile(
    r"[\U0001F300-\U0001FAFF\u2600-\u27BF]|(?<![가-힣])(?:앗!|어머!|헐|ㅋㅋ|ㅎㅎ|비번)(?![가-힣])"
)
_INFORMAL_FOR_FORMAL = re.compile(
    r"[\U0001F300-\U0001FAFF\u2600-\u27BF]|!$|(?<![가-힣])(?:비번|앗!|틀림)(?![가-힣])"
)
_BUTTON_SENTENCE_END = re.compile(r"(?:합니다|해요|하세요|하십시오|됩니다|습니다|세요)[.!?]?$")
_PLACEHOLDER_ELLIPSIS = re.compile(r"(?:\.{3}|…)\s*$")


def _ends_hapsyo(text: str) -> bool:
    """문장이 합쇼체 종결어미('-ㅂ니다/-ㅂ니까/-하십시오/-바랍니다')로 끝나는지 판별한다."""
    core = text.strip().rstrip(".!?")
    if core.endswith(("하십시오", "바랍니다")):
        return True
    if len(core) >= 3 and core.endswith(("니다", "니까")):
        ch = core[-3]
        return "가" <= ch <= "힣" and (ord(ch) - 0xAC00) % 28 == 17  # 받침 'ㅂ'
    return False


def format_gate_input(text: str, component_type: str | None = None) -> str:
    """학습(train_encoder.py)과 동일한 `[ui:<component>] <text>` 입력 형식을 만든다."""
    comp = (component_type or "general").strip().lower()
    if not comp or comp == "auto":
        comp = "general"
    return f"[ui:{comp}] {text.strip()}"


def detect_gate_bypass(text: str, component_type: ComponentType, tone: Tone) -> str | None:
    """톤·컴포넌트 계약 위반이 명백하면 톤-중립 인코더 게이트를 우회할 사유 코드를 돌려준다."""
    s = text.strip()
    if not s:
        return None
    if component_type == ComponentType.BUTTON and (_BUTTON_SENTENCE_END.search(s) or _ends_hapsyo(s)):
        return "comp:button_sentence"
    if component_type == ComponentType.PLACEHOLDER and _PLACEHOLDER_ELLIPSIS.search(s):
        return "comp:placeholder_ellipsis"
    if tone == Tone.FRIENDLY and _ends_hapsyo(s):
        return "tone:friendly_formal_end"
    if tone == Tone.FORMAL:
        if _CASUAL_END.search(s):
            return "tone:formal_casual_end"
        if _INFORMAL_FOR_FORMAL.search(s):
            return "tone:formal_informal"
    if tone == Tone.B2B and _EMOJI_OR_CASUAL_B2B.search(s):
        return "tone:b2b_casual"
    return None


class CopyGate(Protocol):
    """문구 배치에 대해 어색함 확률(0.0~1.0)을 매기는 게이트 인터페이스."""

    def score_batch(self, items: Sequence[tuple[str, str | None]]) -> list[float]:
        """`(text, component_type)` 목록의 어색함 확률 `[0.0, 1.0]`을 반환한다."""
        ...


def _resolve_onnx_files(model_path: Path) -> tuple[Path, Path, dict]:
    """ONNX 모델 파일, tokenizer.json, gate_meta.json(선택)을 찾는다."""
    if not model_path.exists():
        raise FileNotFoundError(f"게이트 모델 경로를 찾을 수 없습니다: {model_path}")

    meta: dict = {}
    if model_path.is_file():
        onnx_file = model_path
        base_dir = model_path.parent
        meta_path = base_dir / "gate_meta.json"
        if meta_path.is_file():
            try:
                raw = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    meta = raw
            except (OSError, ValueError):
                pass
    else:
        base_dir = model_path
        meta_path = base_dir / "gate_meta.json"
        if meta_path.is_file():
            try:
                raw = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    meta = raw
            except (OSError, ValueError):
                pass
        candidates = []
        if isinstance(meta.get("onnx_file"), str):
            candidates.append(base_dir / meta["onnx_file"])
        candidates.extend([base_dir / "model_int8.onnx", base_dir / "model.onnx"])
        onnx_file = next((c for c in candidates if c.is_file()), None)
        if onnx_file is None:
            raise FileNotFoundError(f"ONNX 모델 파일(model_int8.onnx/model.onnx)을 찾을 수 없습니다: {base_dir}")

    tok_file = base_dir / "tokenizer.json"
    if not tok_file.is_file():
        raise FileNotFoundError(f"토크나이저 파일(tokenizer.json)을 찾을 수 없습니다: {tok_file}")
    return onnx_file, tok_file, meta


class OnnxEncoderGate:
    """`torch` 없이 `onnxruntime` + `tokenizers` + `numpy`만으로 동작하는 경량 Layer 4 게이트."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        providers: Sequence[str] | None = None,
        max_len: int | None = None,
        batch_size: int = 32,
        intra_op_threads: int | None = None,
    ) -> None:
        try:
            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise RuntimeError(
                "OnnxEncoderGate를 사용하려면 onnxruntime, tokenizers, numpy가 필요합니다 "
                "(예: `pip install 'koux[gate]'`)."
            ) from exc

        onnx_file, tok_file, meta = _resolve_onnx_files(Path(model_path))
        self._np = np
        self.model_path = onnx_file
        self.batch_size = max(1, batch_size)
        meta_max_len = meta.get("max_len") if isinstance(meta.get("max_len"), int) else 160
        self.max_len = max_len or meta_max_len

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_op_threads is not None and intra_op_threads > 0:
            opts.intra_op_num_threads = intra_op_threads

        selected_providers = list(providers) if providers is not None else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(onnx_file), sess_options=opts, providers=selected_providers)
        self._input_names = {inp.name for inp in self.session.get_inputs()}
        self._output_name = self.session.get_outputs()[0].name

        tok = Tokenizer.from_file(str(tok_file))
        tok.enable_truncation(max_length=self.max_len)
        pad_id = tok.token_to_id("[PAD]")
        tok.enable_padding(pad_id=pad_id if pad_id is not None else 0, pad_token="[PAD]")
        self.tokenizer = tok

    def score_batch(self, items: Sequence[tuple[str, str | None]]) -> list[float]:
        if not items:
            return []
        np = self._np
        texts = [format_gate_input(text, comp) for text, comp in items]
        probs: list[float] = []
        for i in range(0, len(texts), self.batch_size):
            chunk = texts[i : i + self.batch_size]
            encs = self.tokenizer.encode_batch(chunk)
            feed: dict[str, object] = {
                "input_ids": np.asarray([e.ids for e in encs], dtype=np.int64),
                "attention_mask": np.asarray([e.attention_mask for e in encs], dtype=np.int64),
            }
            if "token_type_ids" in self._input_names:
                feed["token_type_ids"] = np.asarray([e.type_ids for e in encs], dtype=np.int64)
            logits = self.session.run([self._output_name], feed)[0]
            shifted = logits - np.max(logits, axis=-1, keepdims=True)
            exp = np.exp(shifted)
            p1 = (exp / np.sum(exp, axis=-1, keepdims=True))[:, 1]
            probs.extend(float(p) for p in p1.tolist())
        return probs


class EncoderGate:
    """로컬 HuggingFace PyTorch 시퀀스 분류 체크포인트(예: KoELECTRA) 기반 Layer 4 게이트."""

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
                "(경량 ONNX 모델은 `pip install 'koux[gate]'`로 실행할 수 있습니다)."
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


def is_onnx_gate_path(model_path: str | Path) -> bool:
    """주어진 경로가 ONNX 게이트(파일 또는 디렉터리)인지 판별한다."""
    path = Path(model_path)
    if path.suffix.lower() == ".onnx":
        return True
    if path.is_dir():
        if (path / "model_int8.onnx").is_file() or (path / "model.onnx").is_file():
            return True
        meta_path = path / "gate_meta.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(meta, dict) and meta.get("format") == "onnx":
                    return True
            except (OSError, ValueError):
                pass
    return False


def load_gate(model_path: str | Path, **kwargs) -> CopyGate:
    """경로 형식을 자동 판별해 ONNX(`OnnxEncoderGate`) 또는 PyTorch(`EncoderGate`) 게이트를 로드한다."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"게이트 모델 경로를 찾을 수 없습니다: {path}")
    if is_onnx_gate_path(path):
        return OnnxEncoderGate(path, **kwargs)
    return EncoderGate(path, **kwargs)


_BYPASS_MESSAGES: dict[str, str] = {
    "comp:button_sentence": "버튼 문구에 서술형 어미 사용 — 간결한 명사·동작형으로 수정 권장",
    "comp:placeholder_ellipsis": "플레이스홀더 끝 말줄임표('...') 제거 권장",
    "tone:friendly_formal_end": "friendly 톤에 합쇼체 어미 혼용 — 해요체로 통일 권장",
    "tone:formal_casual_end": "formal 톤에 해요체 어미 혼용 — 합쇼체로 통일 권장",
    "tone:formal_informal": "formal 톤에 구어·이모지·느낌표 혼용 — 격식 표현으로 수정 권장",
    "tone:b2b_casual": "b2b 톤에 이모지·과도한 구어 혼용 — 간결한 업무 톤으로 수정 권장",
}


NEEDS_REWRITE = "(검토 필요)"  # 정확한 수정안이 없다: 에이전트(또는 사람)가 팀 기준에 맞게 고친다
SOFT_REVIEW = "(LLM 검토 권장)"  # 점수로 짚었다(팀 탐지기·게이트): 볼 만하다는 신호일 뿐, 그대로 둬도 된다
NO_EXACT_FIX = frozenset({NEEDS_REWRITE, SOFT_REVIEW})
_STYLE_MISMATCH = {
    "hapsho": "[team:말투] 이 저장소는 합쇼체(~합니다)인데 해요체로 끝나요. 뜻과 낱말은 그대로 두고 끝맺음만 고치세요",
    "haeyo": "[team:말투] 이 저장소는 해요체(~해요)인데 합쇼체로 끝나요. 뜻과 낱말은 그대로 두고 끝맺음만 고치세요",
}


def gate_lint_items(
    items: Sequence,
    tone: Tone,
    *,
    avoid: dict[str, str] | None = None,
    concepts: dict[str, str] | None = None,
    gate: CopyGate | None = None,
    threshold: float = 0.70,
    request_id: str | None = None,
    project=None,
    team_gate=None,
    team_threshold: float = 0.70,
) -> "AuditResult":
    """LLM 호출 없이 CPU만으로 Layer 3 규칙·금지어·계약 우회·Layer 4 ONNX 게이트 린트를 수행한다."""
    import uuid

    from koux.naturalness import detect_awkward, detect_ux_advisories
    from koux.types import AuditIssue, AuditResult, UxAdvice

    from koux.history import apply_replacements
    from koux.profile import speech_style

    avoid_map = avoid or {}
    team_rules = (project.replacements if project else None) or {}
    team_style = project.speech_style if project else None
    issues: list[AuditIssue] = []
    advisories: list[UxAdvice] = []
    to_score_idx: list[int] = []
    reasons_by_idx: dict[int, tuple[str, str]] = {}

    for idx, it in enumerate(items):
        for adv in detect_ux_advisories(it.text, context=it.context, concepts=concepts):
            advisories.append(
                UxAdvice(
                    id=it.id,
                    original=it.text,
                    term=adv.term,
                    suggestion=adv.suggestion,
                    reason=adv.reason,
                    file=it.file,
                    line=it.line,
                )
            )

        l3 = detect_awkward(it.text, it.component_type, keep_punct=project.keep_punct if project else ())
        avoid_hits = [(bad, good) for bad, good in avoid_map.items() if bad and bad in it.text]
        bypass = detect_gate_bypass(it.text, it.component_type, tone)

        parts: list[str] = []
        suggested = ""
        if avoid_hits:
            cur = it.text
            for bad, good in avoid_hits:
                if good:
                    cur = cur.replace(bad, good)
                    parts.append(f"금지어 '{bad}' → '{good}'")
                else:
                    parts.append(f"금지어 '{bad}' 사용 지양")
            if cur != it.text:
                suggested = cur
        if team_rules:
            base = suggested or it.text
            fixed = apply_replacements(base, team_rules)
            if fixed != base:
                suggested = fixed
                parts.append("팀이 이전 커밋에서 반복해 바꿔 온 표현")
        if team_style and speech_style(it.text) not in (None, team_style):
            parts.append(_STYLE_MISMATCH[team_style])
            suggested = ""  # 끝맺음은 에이전트가 고친다: 낱말만 바꾼 수정안을 그대로 쓰면 말투가 남는다
        if l3:
            suggested = ""
            for m in l3[:3]:
                parts.append(f"[{m.kind}] '{m.token}': {m.guidance}")
        if bypass:
            suggested = ""
            parts.append(f"[{bypass}] {_BYPASS_MESSAGES.get(bypass, bypass)}")

        if parts:
            reasons_by_idx[idx] = (suggested or NEEDS_REWRITE, "; ".join(parts))
        else:
            to_score_idx.append(idx)

    if team_gate is not None and to_score_idx:  # 이 팀이 고쳐 온 종류의 문구
        rest: list[int] = []
        for idx, sc in zip(to_score_idx, team_gate.score([items[i].text for i in to_score_idx])):
            if sc >= team_threshold:
                reasons_by_idx[idx] = (SOFT_REVIEW, f"[team] 이 팀이 이전에 고쳐 온 문구와 비슷해요 (점수 {sc:.2f})")
            else:
                rest.append(idx)
        to_score_idx = rest

    if gate is not None and to_score_idx:
        scores = gate.score_batch([(items[i].text, items[i].component_type.value) for i in to_score_idx])
        for idx, sc in zip(to_score_idx, scores):
            if sc >= threshold:
                reasons_by_idx[idx] = (
                    SOFT_REVIEW,
                    f"[gate] 어색한 한국어 UX 문구 의심 (확률 {sc:.2f} ≥ {threshold:.2f})",
                )

    for idx in sorted(reasons_by_idx):
        it = items[idx]
        sug, reason = reasons_by_idx[idx]
        issues.append(
            AuditIssue(
                id=it.id,
                original=it.text,
                suggested=sug,
                reason=reason,
                file=it.file,
                line=it.line,
            )
        )

    return AuditResult(
        checked_count=len(items),
        issue_count=len(issues),
        issues=issues,
        request_id=request_id or uuid.uuid4().hex[:12],
        advisories=advisories,
    )

