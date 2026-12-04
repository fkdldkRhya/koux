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


def _component_block(glossary: Glossary) -> str:
    lines = []
    for n in glossary.components:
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


def _system(glossary: Glossary) -> str:
    # 시스템 프롬프트는 요청과 무관하게 고정 → 모델 서버의 프롬프트(KV) 캐시가 재사용된다
    tone_block = "\n".join(
        f"- {name} ({t.label}): {t.description}" + (f"\n  예: {' / '.join(t.examples)}" if t.examples else "")
        for name, t in glossary.tones.items()
    )
    return _template("system.md").substitute(tone_block=tone_block, component_block=_component_block(glossary))


def build_verify_messages(edits: list[tuple[MaskedItem, str, str]], tone: Tone, glossary: Glossary) -> list[dict]:
    """고친 문구 재확인: 같은 시스템 프롬프트로 원문·수정안·이유를 보여 주고 원문이 어긴 기준 번호를 묻는다."""
    review = [{"id": i.id, "component_type": i.component_type.value, "original": i.text, "polished": p, "reason": why,
               **({"context": i.context} if i.context else {})}
              for i, p, why in edits]
    user = _template("verify.md").substitute(
        tone_label=glossary.tones[tone.value].label, tone_name=tone.value, review_json=json.dumps(review, ensure_ascii=False),
    )
    return [{"role": "system", "content": _system(glossary)}, {"role": "user", "content": user}]


def build_messages(
    items: list[MaskedItem],
    tone: Tone,
    glossary: Glossary,
    repair_notes: dict[str, str] | None = None,
    max_examples: int = 4,
) -> list[dict]:
    system = _system(glossary)
    payload = [
        {"id": i.id, "text": i.text, "component_type": i.component_type.value, **({"context": i.context} if i.context else {})}
        for i in items
    ]
    repair = ""
    if repair_notes:
        notes = "\n".join(f"- id {k}: {v}" for k, v in repair_notes.items())
        repair = f"\n이전 답에서 아래 문제가 있었습니다. 고쳐서 다시 답하세요.\n{notes}\n"
    user = _template("user.md").substitute(
        tone_label=glossary.tones[tone.value].label, tone_name=tone.value,
        examples_block=_examples_block(glossary, items, tone, max_examples),
        repair_block=repair, items_json=json.dumps(payload, ensure_ascii=False),
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
