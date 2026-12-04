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


class Glossary(BaseModel):
    tones: dict[str, ToneDef]
    components: dict[str, ComponentDef]
    examples: list[Example] = []


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        if k == "examples" and isinstance(v, list):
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
