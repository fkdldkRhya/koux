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
    identifier: str | None = None
    hint: str | None = None


def _template(name: str) -> Template:
    return Template(files("koux").joinpath("prompts", name).read_text(encoding="utf-8"))


def _component_block(glossary: Glossary) -> str:
    lines = []
    for n in glossary.components:
        c = glossary.components[n]
        lines.append(f"- {n}: {c.description}\n  좋은 예: {' / '.join(c.good)}\n  나쁜 예: {' / '.join(c.bad)}")
    return "\n".join(lines)


_UI_ENDING_GUIDANCE = ("확인 질문은", "요청·안내는", "완결된 문장 문구는", "세 단어 이상 문구도", "이 프로젝트는 주로", "이 프로젝트는 합쇼체", "이 프로젝트는 해요체", "이 프로젝트는 격식체")


def _prefers_sentence(glossary: Glossary) -> bool:
    p = glossary.project
    return bool(p and any("서술형 문장 그대로 유지" in g or "명사형으로 줄이지" in g for g in p.guidance))


def _examples_block(glossary: Glossary, items: list[MaskedItem], tone: Tone, max_examples: int) -> str:
    wanted = {i.component_type.value for i in items}
    auto = ComponentType.AUTO.value in wanted
    usable = [e for e in glossary.examples if e.tone in (None, tone.value)]
    if _prefers_sentence(glossary):
        usable = [e for e in usable if "명사형 종결" not in e.reason and e.good != "데이터 없음"]

    def score(e) -> int:
        s = 0
        if e.component and (e.component in wanted or (auto and e.component != ComponentType.API_DOC.value)):
            s += 2
        if e.tone == tone.value:
            s += 1
        return -s

    chosen = sorted(usable, key=score)[:max_examples]
    return "\n".join(
        f"- {e.bad} → (원문 유지) ({e.component or 'general'}: {e.reason})"
        if e.bad == e.good
        else f"- {e.bad} → {e.good} ({e.component or 'general'}: {e.reason})"
        for e in chosen
    )


def _system(glossary: Glossary) -> str:
    # 시스템 프롬프트는 요청과 무관하게 고정 → 모델 서버의 프롬프트(KV) 캐시가 재사용된다
    tone_block = "\n".join(
        f"- {name} ({t.label}): {t.description}" + (f"\n  예: {' / '.join(t.examples)}" if t.examples else "")
        for name, t in glossary.tones.items()
    )
    return _template("system.md").substitute(tone_block=tone_block, component_block=_component_block(glossary))


def _project_block(glossary: Glossary, *, api_doc_only: bool = False) -> str:
    """프로젝트 규칙은 사용자 메시지 앞부분에: 시스템 프롬프트는 고정으로 둬서 KV 캐시를 계속 쓴다."""
    p = glossary.project
    if not p:
        return ""
    guidance = [g for g in p.guidance if not (api_doc_only and g.startswith(_UI_ENDING_GUIDANCE))]
    samples = [] if api_doc_only else p.samples
    if not (p.terms or p.avoid or guidance or samples):
        return ""
    lines = ["프로젝트 규칙 (판단 순서: 보호 용어 지키기 → 객관적 문제 고치기 → 프로젝트 관례 → 기본 가이드):"]
    if p.terms:
        lines.append("- 바꾸지 말 용어: " + ", ".join(p.terms))
    for bad, good in p.avoid.items():
        lines.append(f"- 금지어 '{bad}' → '{good}' (금지어를 대체어로 바꾸는 것은 고칠 이유다)")
    lines += [f"- {g}" for g in guidance]
    if samples:
        lines.append("- 이 프로젝트의 기존 문구 예: " + " / ".join(samples))
    return "\n".join(lines) + "\n\n"


def build_verify_messages(edits: list[tuple[MaskedItem, str, str]], tone: Tone, glossary: Glossary) -> list[dict]:
    """고친 문구 재확인: 같은 시스템 프롬프트로 원문·수정안·이유를 대조해 위반 기준(0~5)을 묻는다."""
    review = [
        {
            "id": i.id, "component_type": i.component_type.value, "original": i.text, "polished": p, "reason": why,
            **({"identifier": i.identifier} if i.identifier else {}),
            **({"context": i.context} if i.context else {}),
        }
        for i, p, why in edits
    ]
    user = _template("verify.md").substitute(
        tone_label=glossary.tones[tone.value].label, tone_name=tone.value, review_json=json.dumps(review, ensure_ascii=False),
    )
    all_api_doc = bool(edits) and all(i.component_type == ComponentType.API_DOC for i, _, _ in edits)
    prefix = _project_block(glossary, api_doc_only=all_api_doc)
    if glossary.api_doc and any(i.component_type == ComponentType.API_DOC for i, _, _ in edits):
        c = glossary.api_doc
        prefix += f"참고 컴포넌트:\n- api_doc: {c.description}\n\n"
    return [{"role": "system", "content": _system(glossary)}, {"role": "user", "content": prefix + user}]


def _extra_guidance_block(glossary: Glossary, items: list[MaskedItem]) -> str:
    """api_doc·hint·identifier가 배치에 있을 때만 사용자 메시지에 짧은 안내를 덧붙인다(일반 UI 호출에는 영향 없음)."""
    lines: list[str] = []
    if glossary.api_doc and any(i.component_type == ComponentType.API_DOC for i in items):
        c = glossary.api_doc
        lines.append(f"- api_doc: {c.description}\n  좋은 예: {' / '.join(c.good)}\n  나쁜 예: {' / '.join(c.bad)}")
    if any(i.hint for i in items):
        lines.append("- 항목에 hint가 있으면 지적된 어색한 조어·풀이·AI체 기호(—, 「」, 남발된 ·)를 자연스러운 한국어로 고치세요. 단 원문에 있는 괄호 코드·조건·핵심 정보·고유명사·동작 구분은 보존하고, 원문에 없는 코드는 절대 덧붙이지 마세요.")
    if any(i.identifier for i in items):
        lines.append("- 항목에 identifier가 있으면 그 식별자가 가리키는 대상과 타입(예: boolean=여부, number=수량·금액, array=목록)을 유지하세요. 단 식별자 이름이나 (boolean)/(number)/(array) 같은 타입 표기를 수정문에 직접 적지 마세요.")
    return ("추가 안내:\n" + "\n".join(lines) + "\n\n") if lines else ""


def build_messages(
    items: list[MaskedItem],
    tone: Tone,
    glossary: Glossary,
    repair_notes: dict[str, str] | None = None,
    max_examples: int = 4,
) -> list[dict]:
    system = _system(glossary)
    payload = [
        {
            "id": i.id, "text": i.text, "component_type": i.component_type.value,
            **({"identifier": i.identifier} if i.identifier else {}),
            **({"context": i.context} if i.context else {}),
            **({"hint": i.hint} if i.hint else {}),
        }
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
    all_api_doc = bool(items) and all(i.component_type == ComponentType.API_DOC for i in items)
    return [{"role": "system", "content": system}, {"role": "user", "content": _project_block(glossary, api_doc_only=all_api_doc) + _extra_guidance_block(glossary, items) + user}]
