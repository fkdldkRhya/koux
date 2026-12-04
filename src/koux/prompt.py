"""glossary와 항목으로 모델 메시지를 조립한다. 템플릿은 prompts/*.md."""

import json
from dataclasses import dataclass
from importlib.resources import files
from string import Template

from koux.glossary import Glossary
from koux.types import ComponentType, Tone


@dataclass
class MaskedItem:
    id: str
    text: str  # 자리표시자로 마스킹된 문구
    component_type: ComponentType
    context: str | None


def _template(name: str) -> Template:
    return Template(files("koux").joinpath("prompts", name).read_text(encoding="utf-8"))


def _component_block(glossary: Glossary, items: list[MaskedItem]) -> str:
    wanted = {i.component_type.value for i in items}
    names = list(glossary.components) if ComponentType.AUTO.value in wanted else [n for n in glossary.components if n in wanted]
    lines = []
    for n in names:
        c = glossary.components[n]
        lines.append(f"- {n}: {c.description}\n  좋은 예: {' / '.join(c.good)}\n  나쁜 예: {' / '.join(c.bad)}")
    return "\n".join(lines)


def _examples_block(glossary: Glossary, items: list[MaskedItem], tone: Tone, max_examples: int) -> str:
    wanted = {i.component_type.value for i in items}
    auto = ComponentType.AUTO.value in wanted
    usable = [e for e in glossary.examples if e.tone in (None, tone.value)]

    def score(e) -> int:
        s = 0
        if e.component and (auto or e.component in wanted):
            s += 2
        if e.tone == tone.value:
            s += 1
        return -s

    chosen = sorted(usable, key=score)[:max_examples]
    return "\n".join(f"- {e.bad} → {e.good} ({e.component or 'general'}: {e.reason})" for e in chosen)


def build_messages(
    items: list[MaskedItem],
    tone: Tone,
    glossary: Glossary,
    repair_notes: dict[str, str] | None = None,
    max_examples: int = 12,
) -> list[dict]:
    t = glossary.tones[tone.value]
    tone_block = t.description + ("\n예: " + " / ".join(t.examples) if t.examples else "")
    system = _template("system.md").substitute(
        tone_label=t.label,
        tone_block=tone_block,
        component_block=_component_block(glossary, items),
        examples_block=_examples_block(glossary, items, tone, max_examples),
    )
    payload = [
        {"id": i.id, "text": i.text, "component_type": i.component_type.value, **({"context": i.context} if i.context else {})}
        for i in items
    ]
    repair = ""
    if repair_notes:
        notes = "\n".join(f"- id {k}: {v}" for k, v in repair_notes.items())
        repair = f"\n이전 답에서 아래 문제가 있었습니다. 고쳐서 다시 답하세요.\n{notes}\n"
    user = _template("user.md").substitute(
        repair_block=repair, items_json=json.dumps(payload, ensure_ascii=False, indent=1)
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
