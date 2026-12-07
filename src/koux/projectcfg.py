"""저장소별 .koux.yaml (톤·glossary 덮어쓰기·대상/제외 경로)."""

import re
from pathlib import Path

import yaml
from pydantic import BaseModel

from koux.types import Tone

CONFIG_NAME = ".koux.yaml"
AUTO_MARKER = "# --- koux auto: 아래는 `koux init`이 생성합니다. 수정은 위쪽에 하세요 ---"


MAX_TERMS = 30  # 팀 서버의 overrides 크기 제한 안에 들어가게
MAX_SAMPLES = 3
MAX_TERM_LEN = 40
FOLLOW_STRONG = 0.7
FOLLOW_WEAK = 0.4
MIN_STRINGS = 15  # 이보다 적으면 관례를 따르지 않는다 (근거 부족)
_STYLE_LABEL = {"friendly": "해요체(~해요)", "b2b": "합쇼체(~합니다)", "formal": "격식체(~합니다)"}


class ProjectConfig(BaseModel):
    root: Path
    tone: Tone | None = None
    product: str | None = None
    glossary: dict = {}
    include: list[str] = []
    exclude: list[str] = []
    terms: list[str] = []
    avoid: dict[str, str] = {}
    concepts: dict[str, str] = {}
    ignore_terms: list[str] = []
    auto: dict | None = None  # koux init이 쓰는 블록. 위쪽 값이 항상 이긴다


def _ira(word: str) -> str:
    """받침이 있으면 '이라', 없으면 '라' ('수정'이라는, '업로드'라는)."""
    c = word[-1:]
    return "이라" if "가" <= c <= "힣" and (ord(c) - 0xAC00) % 28 else "라"


def _auto_axis(cfg: ProjectConfig, name: str) -> dict | None:
    a = cfg.auto or {}
    if a.get("insufficient") or (a.get("strings") or 0) < MIN_STRINGS:
        return None
    axis = a.get(name)
    return axis if isinstance(axis, dict) and axis.get("value") else None


def effective_tone(cfg: ProjectConfig, default: Tone) -> Tone:
    """위쪽 tone > 자동 추정 톤(약하게 이상) > 기본값.
    약하게 단계도 "관례에 맞는 문구는 그대로"라서 목표 톤이 관례와 어긋나면 안 된다. 강하게·약하게의 차이는 지시문과 예시(project_overrides)다."""
    if cfg.tone:
        return cfg.tone
    axis = _auto_axis(cfg, "tone")
    if axis and (axis.get("follow") or 0) >= FOLLOW_WEAK:
        try:
            return Tone(axis["value"])
        except ValueError:
            pass
    return default


MIN_ENDING_USES = 5
_ENDING_RULE = {
    ("question", "soft"): "확인 질문은 '~할까요?'로 끝낸다. '~하시겠습니까?'로 바꾸지 않는다.",
    ("question", "formal"): "확인 질문은 '~하시겠습니까?'로 끝낸다. '~할까요?'로 바꾸지 않는다.",
    ("request", "세요"): "요청·안내는 '~하세요'로 끝낸다. '~해 주세요'·'~해 주십시오'로 바꾸지 않는다.",
    ("request", "주세요"): "요청·안내는 '~해 주세요'로 끝낸다.",
    ("request", "십시오"): "요청·안내는 '~해 주십시오'로 끝낸다.",
    ("sentence", "sentence"): "완결된 문장 문구는 명사형 대신 서술형 문장 그대로 유지한다.",
    ("sentence", "noun"): "세 단어 이상 문구도 명사형(~없음, ~함)으로 짧게 쓴다.",
}


def _ending_guidance(a: dict) -> list[str]:
    """저장소에서 잰 끝맺음 × 품질이 약하게 따라가기 이상이고 5번 이상 나왔으면 지침으로."""
    q = a.get("quality") or 0
    out = []
    for name, e in (a.get("endings") or {}).items():
        if not isinstance(e, dict) or (e.get("n") or 0) < MIN_ENDING_USES or (e.get("share") or 0) * q < FOLLOW_WEAK:
            continue
        if rule := _ENDING_RULE.get((name, e.get("value"))):
            out.append(rule)
    return out


_SAFE_WORD = re.compile(r"[가-힣A-Za-z0-9]{1,12}( [가-힣A-Za-z0-9]{1,12})?")
_TONE_STYLE = {"b2b": "hapsho", "formal": "hapsho", "friendly": "haeyo"}


def project_overrides(cfg: ProjectConfig) -> dict | None:
    """엔진에 넘길 overrides: 위쪽 glossary 덮어쓰기 + {"project": 용어·금지어·관례}."""
    a = cfg.auto or {}
    ignore = set(cfg.ignore_terms)
    terms: list[str] = []
    # 미확정 auto.term_candidates는 강제 보호하지 않는다(일반 용언 혼입 시 정상 교정 차단 방지).
    # 사람이 .koux.yaml 상단 `terms:`에 올린 확정 용어만 보호한다.
    for t in cfg.terms:
        if isinstance(t, str) and t.strip() and t.strip() not in ignore and t.strip() not in terms and len(t.strip()) <= MAX_TERM_LEN:
            terms.append(t.strip())
    guidance: list[str] = []
    samples: list[str] = []
    axis = _auto_axis(cfg, "tone")
    if axis and not cfg.tone:
        f, label = axis.get("follow") or 0, _STYLE_LABEL.get(axis["value"], axis["value"])
        if f >= FOLLOW_STRONG:
            guidance.append(f"이 프로젝트는 {label}로 일관된다. 관례에 맞는 문구는 말투 때문에 고치지 말고, 어긋난 문구는 관례 쪽으로 고친다.")
            samples = [s for s in (a.get("samples") or []) if isinstance(s, str)][:MAX_SAMPLES]
        elif f >= FOLLOW_WEAK:
            guidance.append(f"이 프로젝트는 주로 {label}를 쓴다. 관례에 맞는 문구는 말투 때문에 고치지 않는다.")
    if (a.get("strings") or 0) >= MIN_STRINGS and not a.get("insufficient"):
        guidance += _ending_guidance(a)
        preferred_words = [
            word for word, f in (a.get("words") or {}).items()
            if isinstance(word, str) and _SAFE_WORD.fullmatch(word) and isinstance(f, (int, float)) and f >= FOLLOW_WEAK
        ]  # 낱말 자리에는 낱말만: 저장소가 쓴 값이 에이전트 안내문에 문장으로 실리지 않게
        if len(preferred_words) == 1:
            w = preferred_words[0]
            guidance.append(f"이 프로젝트는 '{w}'{_ira(w)}는 단어를 쓴다. 같은 뜻의 다른 단어로 바꾸지 않는다.")
        elif len(preferred_words) > 1:
            joined = "·".join(f"'{w}'" for w in preferred_words)
            guidance.append(f"이 프로젝트는 {joined} 단어를 우선 쓴다. 같은 뜻의 다른 단어로 바꾸지 않는다.")
    product = (cfg.product or "").strip() or (a.get("product") if isinstance(a.get("product"), str) else None)
    if product:
        product = product.strip()[:160]
    # auto.concepts는 코드 주석 기반 제안용이므로 프롬프트에 자동 주입하지 않고,
    # 사람이 .koux.yaml 상단 `concepts:`에 확정한 정의만 주입한다.
    concepts: dict[str, str] = {}
    for k, v in cfg.concepts.items():
        if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip() and k.strip() not in ignore:
            concepts[k.strip()[:MAX_TERM_LEN]] = v.strip()[:160]
    # 팀이 반복해 바꿔 온 낱말: 사람이 avoid에 직접 적은 것과 ignore_terms는 건드리지 않는다
    repl = {u: v for u, v in (a.get("replacements") or {}).items()
            if isinstance(u, str) and isinstance(v, str) and u not in ignore and u not in cfg.avoid}
    style = None
    if axis and not cfg.tone and (axis.get("follow") or 0) >= FOLLOW_STRONG:
        style = _TONE_STYLE.get(axis["value"])
    project = {k: v for k, v in {
        "product": product,
        "replacements": dict(list(repl.items())[:40]),
        "speech_style": style,
        "keep_punct": [k for k in ("「」", "·", "—") if isinstance((a.get("punct") or {}).get(k), int)],
        "edit_examples": [[x[0][:80], x[1][:80]] for x in (a.get("edit_examples") or [])
                          if isinstance(x, list) and len(x) == 2 and all(isinstance(t, str) for t in x)][:12],
        "terms": terms[:MAX_TERMS],
        "avoid": dict(list(cfg.avoid.items())[:MAX_TERMS]),
        "concepts": dict(list(concepts.items())[:MAX_TERMS]),
        "guidance": guidance[:8],
        "samples": samples,
    }.items() if v}
    out = dict(cfg.glossary)
    if project:
        out["project"] = project
    return out or None


def write_auto_block(path: Path, auto: dict) -> None:
    """표시줄 아래 auto: 블록만 통째로 바꾼다. 위쪽(사람이 쓴 설정·주석)은 다시 직렬화하지 않고 그대로 둔다."""
    path = Path(path)
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    upper = text.split(AUTO_MARKER, 1)[0] if AUTO_MARKER in text else text
    if upper and not upper.endswith("\n"):
        upper += "\n"
    if upper and AUTO_MARKER not in text:
        upper += "\n"
    block = yaml.safe_dump({"auto": auto}, allow_unicode=True, sort_keys=False, default_flow_style=None, width=1000)
    path.write_text(upper + AUTO_MARKER + "\n" + block, encoding="utf-8")


def load_project_config(start: Path) -> ProjectConfig:
    start = Path(start).resolve()
    if start.is_file():
        start = start.parent
    git_root = None
    for d in [start, *start.parents]:
        cfg = d / CONFIG_NAME
        if cfg.is_file():
            data = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
            return ProjectConfig(root=d, **data)
        if (d / ".git").exists():
            git_root = d
            break
    return ProjectConfig(root=git_root or start)
