"""glossary와 항목으로 모델 메시지를 조립한다. 템플릿은 prompts/*.md."""

import json
import re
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
    examples = [] if api_doc_only else p.edit_examples
    if not (p.product or p.terms or p.avoid or p.concepts or guidance or samples or examples):
        return ""
    lines = ["프로젝트 규칙 (판단 순서: 보호 용어 지키기 → 객관적 문제 고치기 → 프로젝트 관례 → 기본 가이드):"]
    if p.product:
        lines.append(f"- 제품/도메인: {p.product}")
    if p.terms:
        lines.append("- 바꾸지 말 용어: " + ", ".join(p.terms))
    for bad, good in p.avoid.items():
        lines.append(f"- 금지어 '{bad}' → '{good}' (금지어를 대체어로 바꾸는 것은 고칠 이유다)")
    if p.concepts:
        concept_str = "; ".join(f"'{k}'={v}" for k, v in list(p.concepts.items())[:12])
        lines.append(f"- 도메인 용어 의미: {concept_str}")
    lines += [f"- {g}" for g in guidance]
    if samples:
        lines.append("- 이 프로젝트의 기존 문구 예: " + " / ".join(samples))
    if examples:
        lines.append("- 이 팀이 실제로 고친 예(낱말이 달라도 같은 방향이면 같은 식으로 고친다): " + " / ".join(f"'{a}' → '{b}'" for a, b in examples))
    return "\n".join(lines) + "\n\n"


_CODE_NOISE = re.compile(r"[{};<>]|=>|\b(?:const|let|var|return|export|function|import|className)\b")
_COMMENT_TEXT = re.compile(r"(?://|/\*|\*)\s*([^*\/\n]*[가-힣][^*\/\n]{3,70})")
_KO_QUOTED = re.compile(r'["\']([^"\'\n]{2,40}[가-힣][^"\'\n]{0,40})["\']')
_JSX_HEADING = re.compile(r"<h[1-4][^>]*>\s*([가-힣A-Za-z0-9][가-힣A-Za-z0-9 ·_-]{1,28})")


def _compact_context(ctx: str | None, max_len: int = 180, exclude: str | None = None) -> str | None:
    """짧은 자연어 context는 그대로 두고, 여러 줄 코드 스니펫은 모델 JSON 출력을 깨지 않게 핵심 메타·라벨·주석만 압축한다."""
    if not ctx:
        return None
    s = ctx.strip()
    if "\n" not in s and len(s) <= max_len:
        return s
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    parts: list[str] = []
    code_lines: list[str] = []
    for ln in lines:
        if ln.startswith("[파일:") or ln.startswith("참고 라벨(") or ln.startswith("섹션:"):
            parts.append(ln)
        else:
            code_lines.append(ln)
    code_blob = "\n".join(code_lines)
    if not any(p.startswith("섹션:") for p in parts):
        if hm := _JSX_HEADING.search(code_blob):
            parts.append(f"섹션: {hm.group(1).strip()}")
    comments = [m.group(1).strip() for m in _COMMENT_TEXT.finditer(code_blob)]
    if comments:
        parts.append("주석: " + comments[0][:70])
    # 참고 라벨이 없을 때만 주변 형제 한글 문구(자기 자신 제외, 최대 2개)를 짧게 붙인다
    if not any(p.startswith("참고 라벨(") for p in parts):
        siblings: list[str] = []
        ex = (exclude or "").strip()
        for q in _KO_QUOTED.findall(code_blob):
            q = q.strip()
            if q and q != ex and q not in siblings and len(q) <= 36:
                siblings.append(q)
            if len(siblings) >= 2:
                break
        if siblings and not comments:
            parts.append("주변 문구: " + " / ".join(siblings))
    if not parts:
        cleaned = " ".join(_CODE_NOISE.sub(" ", s).split())
        return cleaned[:max_len] or None
    out = " | ".join(parts)
    return out[:max_len]


def build_verify_messages(edits: list[tuple[MaskedItem, str, str]], tone: Tone, glossary: Glossary) -> list[dict]:
    """고친 문구 재확인: 같은 시스템 프롬프트로 원문·수정안·이유를 대조해 위반 기준(0~5)을 묻는다."""
    review = []
    for i, p, why in edits:
        c = _compact_context(i.context, exclude=i.text)
        review.append({
            "id": i.id, "component_type": i.component_type.value, "original": i.text, "polished": p,
            **({"reason": why} if why else {}),
            **({"identifier": i.identifier} if i.identifier else {}),
            **({"context": c} if c else {}),
        })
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
    """api_doc·hint·identifier·context가 배치에 있을 때만 사용자 메시지에 짧은 안내를 덧붙인다(일반 UI 호출에는 영향 없음)."""
    lines: list[str] = []
    if glossary.api_doc and any(i.component_type == ComponentType.API_DOC for i in items):
        c = glossary.api_doc
        lines.append(f"- api_doc: {c.description}\n  좋은 예: {' / '.join(c.good)}\n  나쁜 예: {' / '.join(c.bad)}")
    if any(i.hint for i in items):
        lines.append(
            "- 항목에 hint가 있으면 기호(—, 「」, ·)만 기계적으로 바꾸고 멈추지 말고, 문장 전체의 어색한 개발자투·직역투 서술어(돌아갑니다·더함·기다립니다·지점을 만드세요 등)도 함께 자연스럽게 다듬으세요. "
            "단 '모두 준비됨.'처럼 서술어 없는 짧은 조각으로 뚝 끊지 말고 매끄럽게 이어 쓰며, 원문의 괄호 코드·조건·핵심 정보·고유명사·동작 구분은 보존하세요."
        )
    if any(i.identifier for i in items):
        lines.append("- 항목에 identifier가 있으면 그 식별자가 가리키는 대상과 타입(예: boolean=여부, number=수량·금액, array=목록)을 유지하세요. 단 식별자 이름이나 (boolean)/(number)/(array) 같은 타입 표기를 수정문에 직접 적지 마세요.")
    if any(i.context for i in items):
        lines.append("- 항목에 context(파일·노출면·참고 라벨·주변 문구)가 있으면 인접한 버튼명·형제 선택지와 톤·용어를 맞추고, 코드 내부 변수명이나 메타 표기는 수정문에 적지 마세요.")
    return ("추가 안내:\n" + "\n".join(lines) + "\n\n") if lines else ""


def build_advise_messages(items: list[dict], glossary: Glossary) -> list[dict]:
    """비즈니스 로직·도메인 맥락 기반 UX 추천 패스 메시지."""
    compact_items = [
        {**it, **({"context": _compact_context(it["context"], max_len=240, exclude=it.get("original"))} if it.get("context") else {})}
        for it in items
    ]
    user = _template("advise.md").substitute(items_json=json.dumps(compact_items, ensure_ascii=False))
    prefix = _project_block(glossary)
    return [{"role": "user", "content": prefix + user}]


def build_messages(
    items: list[MaskedItem],
    tone: Tone,
    glossary: Glossary,
    repair_notes: dict[str, str] | None = None,
    max_examples: int = 4,
    *,
    include_reason: bool = True,
) -> list[dict]:
    system = _system(glossary)
    payload = []
    for i in items:
        c = _compact_context(i.context, exclude=i.text)
        payload.append({
            "id": i.id, "text": i.text, "component_type": i.component_type.value,
            **({"identifier": i.identifier} if i.identifier else {}),
            **({"context": c} if c else {}),
            **({"hint": i.hint} if i.hint else {}),
        })
    repair = ""
    if repair_notes:
        notes = "\n".join(f"- id {k}: {v}" for k, v in repair_notes.items())
        repair = f"\n이전 답에서 아래 문제가 있었습니다. 고쳐서 다시 답하세요.\n{notes}\n"
    user = _template("user.md").substitute(
        tone_label=glossary.tones[tone.value].label, tone_name=tone.value,
        examples_block=_examples_block(glossary, items, tone, max_examples),
        repair_block=repair, items_json=json.dumps(payload, ensure_ascii=False),
    )
    reason_note = "" if include_reason else '출력 형식: reason 키를 생략하고 {"items": [{"id": "...", "polished": "..."}]}만 출력하세요.\n\n'
    all_api_doc = bool(items) and all(i.component_type == ComponentType.API_DOC for i in items)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": _project_block(glossary, api_doc_only=all_api_doc) + _extra_guidance_block(glossary, items) + reason_note + user},
    ]
