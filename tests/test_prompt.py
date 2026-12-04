import json

from koux.prompt import MaskedItem, build_messages
from koux.types import ComponentType, Tone


def _examples(msgs):
    block = msgs[-1]["content"].split("<examples>")[1].split("</examples>")[0]
    return [l for l in block.splitlines() if l.startswith("- ")]


def test_contains_tone_components_and_items(glossary):
    msgs = build_messages([MaskedItem("a", "이 줄을 뺍니다", ComponentType.BUTTON, None)], Tone.FRIENDLY, glossary)
    assert msgs[0]["role"] == "system" and msgs[-1]["role"] == "user"
    body = msgs[0]["content"] + msgs[-1]["content"]
    assert glossary.tones["friendly"].description in body
    assert glossary.components["button"].description in body
    assert '"id": "a"' in msgs[-1]["content"]
    assert "⟦" in msgs[0]["content"]  # 보존 지시


def test_items_json_is_valid(glossary):
    msgs = build_messages([MaskedItem("a", "⟦0⟧님", ComponentType.TOAST, "결제 완료 화면")], Tone.FRIENDLY, glossary)
    payload = msgs[-1]["content"].split("<items>")[1].split("</items>")[0]
    assert json.loads(payload) == [{"id": "a", "text": "⟦0⟧님", "component_type": "toast", "context": "결제 완료 화면"}]


def test_system_prompt_is_static_for_cache(glossary):
    a = build_messages([MaskedItem("a", "x", ComponentType.BUTTON, None)], Tone.FRIENDLY, glossary)
    b = build_messages([MaskedItem("b", "y", ComponentType.TOAST, "ctx")], Tone.FORMAL, glossary, {"b": "n"})
    assert a[0]["content"] == b[0]["content"]
    assert "목표 톤" in b[-1]["content"] and glossary.tones["formal"].label in b[-1]["content"]


def test_auto_includes_all_component_descriptions(glossary):
    msgs = build_messages([MaskedItem("a", "저장", ComponentType.AUTO, "<Button>저장</Button>")], Tone.B2B, glossary)
    assert all(c.description in msgs[0]["content"] for c in glossary.components.values())


def test_repair_notes_rendered(glossary):
    msgs = build_messages([MaskedItem("a", "x", ComponentType.GENERAL, None)], Tone.FRIENDLY, glossary, {"a": "⟦0⟧ 누락"})
    assert "⟦0⟧ 누락" in msgs[-1]["content"]


def test_examples_capped(glossary):
    msgs = build_messages([MaskedItem("a", "x", ComponentType.GENERAL, None)], Tone.FRIENDLY, glossary, max_examples=2)
    assert len(_examples(msgs)) == 2


def test_examples_prefer_matching_component_and_tone(glossary):
    msgs = build_messages([MaskedItem("a", "x", ComponentType.BUTTON, None)], Tone.FRIENDLY, glossary, max_examples=3)
    assert all("(button" in l for l in _examples(msgs))


def test_examples_exclude_other_tone(glossary):
    msgs = build_messages([MaskedItem("a", "x", ComponentType.TOAST, None)], Tone.FRIENDLY, glossary)
    assert not any("계정을 삭제했습니다" in l for l in _examples(msgs))


def test_items_sent_on_one_line(glossary):  # 들여쓴 입력은 모델이 출력에서 따라 해 토큰을 낭비한다
    user = build_messages([MaskedItem("a", "저장", ComponentType.BUTTON, None), MaskedItem("b", "취소", ComponentType.BUTTON, None)], Tone.FRIENDLY, glossary)[1]["content"]
    assert "\n" not in user.split("<items>\n")[1].split("\n</items>")[0]


def test_output_schema_is_id_polished_reason(glossary):  # changed·component_type은 코드가 계산 → 출력 토큰 절약
    system = build_messages([MaskedItem("a", "저장", ComponentType.BUTTON, None)], Tone.FRIENDLY, glossary)[0]["content"]
    assert '{"id": "입력 id", "polished": "최종 문구", "reason":' in system
    assert '"changed"' not in system and '"component_type": "컴포넌트"' not in system
