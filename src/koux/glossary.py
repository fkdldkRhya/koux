"""glossary.yaml: 톤·컴포넌트·예시. 판정 규칙이 아니라 프롬프트 참고서."""

from importlib.resources import files
from pathlib import Path

import yaml
from pydantic import BaseModel


class ToneDef(BaseModel):
    label: str
    description: str
    examples: list[str] = []


class ComponentDef(BaseModel):
    description: str
    good: list[str] = []
    bad: list[str] = []


class Example(BaseModel):
    bad: str
    good: str
    reason: str
    component: str | None = None
    tone: str | None = None


class ProjectRules(BaseModel):
    """저장소별 규칙: .koux.yaml에서 만들어 overrides의 "project"로 엔진까지 간다."""

    product: str | None = None  # 제품·도메인 한 줄 요약
    terms: list[str] = []  # 바꾸면 안 되는 용어 (검증에서 강제)
    avoid: dict[str, str] = {}  # 금지어 → 대체어
    concepts: dict[str, str] = {}  # 도메인 용어 → 실제 비즈니스 의미·권장 UX 표기
    guidance: list[str] = []  # 관례 지시문 (따라갈 정도만큼)
    samples: list[str] = []  # 이 프로젝트의 기존 문구 예
    replacements: dict[str, str] = {}  # 팀이 기록에서 반복해 바꿔 온 낱말 → 대신 쓰는 낱말 (모델 없이 적용)
    edit_examples: list[list[str]] = []  # 팀이 실제로 고친 [전, 후] 예 (기록에서)
    keep_punct: list[str] = []  # 팀이 일부러 쓰는 문장부호("「」", "·", "—"): AI체로 보지 않는다
    speech_style: str | None = None  # 저장소의 말투("hapsho"|"haeyo"): 어긋난 문구는 게이트를 건너뛰어 리라이터로


class Glossary(BaseModel):
    tones: dict[str, ToneDef]
    components: dict[str, ComponentDef]
    api_doc: ComponentDef | None = None
    examples: list[Example] = []
    do_not_conflate: list[list[str]] = []  # 서로 바꾸면 뜻이 왜곡되는 동작·개념 쌍 (예: ["적용", "저장"])
    project: ProjectRules | None = None


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        if k in ("examples", "do_not_conflate") and isinstance(v, list):
            out[k] = list(out.get(k, [])) + v
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def merge_glossary(base: Glossary, overrides: dict) -> Glossary:
    if not overrides:
        return base
    return Glossary.model_validate(_deep_merge(base.model_dump(), overrides))


def load_glossary(path: Path | None = None) -> Glossary:
    raw = yaml.safe_load(files("koux").joinpath("glossary_default.yaml").read_text(encoding="utf-8"))
    g = Glossary.model_validate(raw)
    if path:
        over = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        g = merge_glossary(g, over)
    return g
