"""Layer 4 CopyGate 및 Engine 사전 필터링 라우팅 단위 테스트."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from fakes import FakeAdapter, replacer
from koux.engine import Engine
from koux.gate import EncoderGate, format_gate_input
from koux.types import ComponentType, CopyItem, Tone


class FakeGate:
    """테스트용 결정적 가짜 게이트."""

    def __init__(self, scores: dict[str, float], default: float = 0.0) -> None:
        self.scores = scores
        self.default = default
        self.calls: list[list[tuple[str, str | None]]] = []

    def score_batch(self, items: Sequence[tuple[str, str | None]]) -> list[float]:
        batch = list(items)
        self.calls.append(batch)
        return [self.scores.get(text, self.default) for text, _ in batch]


def test_format_gate_input():
    assert format_gate_input("  저장했어요  ", "toast") == "[ui:toast] 저장했어요"
    assert format_gate_input("삭제", "auto") == "[ui:general] 삭제"
    assert format_gate_input("삭제", None) == "[ui:general] 삭제"


async def test_gate_skips_clean_items_and_routes_l3_avoid_and_high_score(settings, glossary):
    # 1) clean low-score -> gate skips (never sent to LLM)
    # 2) clean high-score -> gate passes to LLM
    # 3) Layer 3 hit -> bypasses gate (not even scored by gate) and goes to LLM
    # 4) project avoid hit -> bypasses gate and goes to LLM
    items = [
        CopyItem(id="clean", text="설정을 저장했어요.", component_type=ComponentType.TOAST),
        CopyItem(id="high", text="요청하신 작업은 현재 진행 불가합니다.", component_type=ComponentType.ERROR),
        CopyItem(id="l3", text="당신의 계정이 성공적으로 삭제되었습니다.", component_type=ComponentType.TOAST),
        CopyItem(id="avoid", text="어드민 페이지에서 설정할 수 있어요.", component_type=ComponentType.GENERAL),
    ]
    fake_gate = FakeGate(
        {
            "설정을 저장했어요.": 0.08,
            "요청하신 작업은 현재 진행 불가합니다.": 0.84,
            "어드민 페이지에서 설정할 수 있어요.": 0.02,  # avoid hit must bypass gate!
        }
    )
    adapter = FakeAdapter(
        replacer(
            {
                "요청하신 작업은 현재 진행 불가합니다.": ("지금은 이 작업을 할 수 없어요.", "자연스러운 표현"),
                "당신의 계정이 성공적으로 삭제되었습니다.": ("계정을 삭제했어요.", "번역투"),
                "어드민 페이지에서 설정할 수 있어요.": ("관리자 페이지에서 설정할 수 있어요.", "금지어"),
            }
        )
    )
    eng = Engine(adapter, glossary, settings, gate=fake_gate)
    overrides = {"project": {"avoid": {"어드민": "관리자"}}}
    outcomes, trace = await eng.run(items, Tone.FRIENDLY, overrides=overrides, verify=False, gate_threshold=0.65)

    by_id = {o.id: o for o in outcomes}
    assert by_id["clean"].changed is False and by_id["clean"].polished == "설정을 저장했어요."
    assert by_id["high"].changed is True and by_id["high"].polished == "지금은 이 작업을 할 수 없어요."
    assert by_id["l3"].changed is True and by_id["l3"].polished == "계정을 삭제했어요."
    assert by_id["avoid"].changed is True and by_id["avoid"].polished == "관리자 페이지에서 설정할 수 있어요."

    # Gate only scored items not already caught by Layer 3 or avoid
    assert len(fake_gate.calls) == 1
    scored_texts = [t for t, _ in fake_gate.calls[0]]
    assert scored_texts == ["설정을 저장했어요.", "요청하신 작업은 현재 진행 불가합니다."]

    # Trace recorded gate step stats accurately
    gate_steps = [s for s in trace.steps if s.name == "gate"]
    assert len(gate_steps) == 1
    meta = gate_steps[0].data
    assert meta["checked"] == 4
    assert meta["l3_hits"] == 1
    assert meta["avoid_hits"] == 1
    assert meta["gate_hits"] == 1
    assert meta["skipped"] == 1
    assert meta["to_model"] == 3


async def test_gate_zero_llm_calls_when_all_skipped(settings, glossary):
    adapter = FakeAdapter([])  # would crash if LLM is called
    fake_gate = FakeGate({}, default=0.05)
    eng = Engine(adapter, glossary, settings, gate=fake_gate)

    result = await eng.audit(
        [
            CopyItem(id="1", text="변경을 저장했어요.", component_type=ComponentType.TOAST),
            CopyItem(id="2", text="이메일 주소를 입력하세요.", component_type=ComponentType.PLACEHOLDER),
        ],
        Tone.FRIENDLY,
        verify=False,
    )
    assert result.checked_count == 2
    assert result.issue_count == 0
    assert result.failed_ids == []
    assert len(adapter.calls) == 0


async def test_gate_threshold_override_controls_routing(settings, glossary):
    item = CopyItem(id="1", text="변경 사항을 저장했습니다.", component_type=ComponentType.TOAST)
    fake_gate = FakeGate({"변경 사항을 저장했습니다.": 0.55})
    adapter = FakeAdapter(replacer({"변경 사항을 저장했습니다.": ("변경 내용을 저장했어요.", "해요체")}))
    eng = Engine(adapter, glossary, settings, gate=fake_gate)

    # Above threshold 0.50 -> sent to LLM
    r_pass = await eng.polish(item.text, item.component_type, Tone.FRIENDLY, gate_threshold=0.50)
    assert r_pass.changed is True and len(adapter.calls) == 1

    # Below threshold 0.70 -> skipped by gate
    r_skip = await eng.polish(item.text, item.component_type, Tone.FRIENDLY, gate_threshold=0.70)
    assert r_skip.changed is False and len(adapter.calls) == 1


def test_encoder_gate_missing_deps_or_missing_path(tmp_path):
    """코어 venv에 torch가 없으면 RuntimeError, 있으면 존재하지 않는 경로에 FileNotFoundError."""
    with pytest.raises((RuntimeError, FileNotFoundError)):
        EncoderGate(tmp_path / "does-not-exist")
