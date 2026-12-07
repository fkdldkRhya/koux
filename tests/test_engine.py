import json

import pytest

from fakes import FakeAdapter, echo_unchanged
from koux.adapters.base import AdapterError
from koux.engine import Engine
from koux.types import ComponentType, CopyItem, Tone


def resp(*items):
    keys = ["id", "component_type", "changed", "polished", "reason"]
    return json.dumps({"items": [dict(zip(keys, i)) for i in items]}, ensure_ascii=False)


@pytest.fixture
def engine_with(settings, glossary):
    def make(responses, settings=settings):
        return Engine(FakeAdapter(responses), glossary, settings)

    return make


async def test_only_changed_returned(engine_with):
    eng = engine_with([resp(("1", "button", True, "줄 삭제", "버튼은 명사형"), ("2", "label", False, "이메일", ""))])
    r = await eng.audit(
        [CopyItem(id="1", text="이 줄을 뺍니다", component_type="button", file="A.tsx", line=3), CopyItem(id="2", text="이메일", component_type="label")],
        Tone.FRIENDLY,
    )
    assert (r.checked_count, r.issue_count, r.issues[0].suggested) == (2, 1, "줄 삭제")
    assert (r.issues[0].file, r.issues[0].line, r.issues[0].reason) == ("A.tsx", 3, "버튼은 명사형")


async def test_placeholder_restored(engine_with):
    eng = engine_with([resp(("1", "toast", True, "⟦0⟧님, 저장했어요", "해요체"))])
    r = await eng.audit([CopyItem(id="1", text="{name}님, 저장이 완료되었습니다")], Tone.FRIENDLY)
    assert r.issues[0].suggested == "{name}님, 저장했어요"


async def test_placeholder_loss_repaired_then_fallback(engine_with):
    bad = resp(("1", "toast", True, "저장했어요", "x"))
    eng = engine_with([bad, bad, bad])
    outs, trace = await eng.run([CopyItem(id="1", text="{name}님 저장 완료")], Tone.FRIENDLY)
    assert outs[0].changed is False and outs[0].polished == "{name}님 저장 완료"
    assert outs[0].fallback_reason.startswith("placeholder_mismatch")
    assert len(eng.adapter.calls) == 3 and "repair" in [s.name for s in trace.steps]
    assert "누락" in eng.adapter.calls[1][-1]["content"] or "자리표시자" in eng.adapter.calls[1][-1]["content"]


async def test_repair_succeeds(engine_with):
    eng = engine_with([resp(("1", "toast", True, "저장했어요", "x")), resp(("1", "toast", True, "⟦0⟧님, 저장했어요", "x"))])
    outs, _ = await eng.run([CopyItem(id="1", text="{name}님 저장 완료")], Tone.FRIENDLY)
    assert outs[0].polished == "{name}님, 저장했어요" and outs[0].fallback_reason is None


async def test_missing_and_unknown_ids(engine_with):
    eng = engine_with([resp(("9", "general", True, "x", "x")), resp(("1", "general", True, "계속하기", "버튼"))])
    outs, _ = await eng.run([CopyItem(id="1", text="계속 진행하세요")], Tone.FRIENDLY)
    assert outs[0].polished == "계속하기"


async def test_bad_json_repaired(engine_with):
    eng = engine_with(["죄송합니다", resp(("1", "general", True, "계속하기", "버튼"))])
    outs, _ = await eng.run([CopyItem(id="1", text="계속 진행하세요")], Tone.FRIENDLY)
    assert outs[0].polished == "계속하기"


async def test_adapter_down_falls_back(engine_with):
    eng = engine_with([AdapterError("connect")])
    outs, _ = await eng.run([CopyItem(id="1", text="저장")], Tone.FRIENDLY)
    assert outs[0].changed is False and outs[0].fallback_reason.startswith("model_unavailable")


async def test_non_korean_skipped(engine_with):
    eng = engine_with([])
    outs, _ = await eng.run([CopyItem(id="1", text="OK")], Tone.FRIENDLY)
    assert outs[0].changed is False and eng.adapter.calls == []


async def test_batching(engine_with, settings):
    settings.batch_size = 2
    eng = engine_with(echo_unchanged, settings=settings)
    outs, _ = await eng.run([CopyItem(id=str(i), text="가나다") for i in range(3)], Tone.FRIENDLY)
    assert len(eng.adapter.calls) == 2 and [o.id for o in outs] == ["0", "1", "2"]


async def test_unchanged_but_flagged_corrected(engine_with):
    eng = engine_with([resp(("1", "general", True, "저장", "x"))])
    outs, _ = await eng.run([CopyItem(id="1", text="저장")], Tone.FRIENDLY)
    assert outs[0].changed is False


async def test_empty_polished_rejected(engine_with):
    eng = engine_with([resp(("1", "general", True, "", "x"))] * 3)
    outs, _ = await eng.run([CopyItem(id="1", text="저장해요")], Tone.FRIENDLY)
    assert outs[0].changed is False and outs[0].fallback_reason.startswith("empty")


async def test_auto_component_inferred(engine_with):
    eng = engine_with([resp(("1", "button", True, "줄 삭제", "x"))])
    outs, _ = await eng.run([CopyItem(id="1", text="이 줄을 뺍니다", component_type=ComponentType.AUTO)], Tone.FRIENDLY)
    assert outs[0].component_type == "button"


async def test_trace_records_steps_and_prompt(engine_with):
    eng = engine_with([resp(("1", "button", True, "줄 삭제", "x"))])
    _, trace = await eng.run([CopyItem(id="1", text="이 줄을 뺍니다")], Tone.FRIENDLY)
    names = [s.name for s in trace.steps]
    for n in ["normalize", "assemble", "call", "parse", "validate", "record"]:
        assert n in names
    assemble = next(s for s in trace.steps if s.name == "assemble")
    call = next(s for s in trace.steps if s.name == "call")
    assert assemble.data["messages"][0]["role"] == "system" and "줄 삭제" in call.data["raw"]


async def test_polish(engine_with):
    eng = engine_with([resp(("1", "button", True, "줄 삭제", "버튼"))])
    r = await eng.polish("이 줄을 뺍니다", ComponentType.BUTTON, Tone.FRIENDLY)
    assert (r.polished, r.changed, r.adapter, r.tone) == ("줄 삭제", True, "fake:test", Tone.FRIENDLY)


async def test_overrides_reach_prompt(engine_with):
    eng = engine_with(echo_unchanged)
    await eng.run([CopyItem(id="1", text="가나")], Tone.FRIENDLY, overrides={"tones": {"friendly": {"description": "OVERRIDE_TONE"}}})
    assert "OVERRIDE_TONE" in eng.adapter.calls[0][0]["content"]


async def test_recorder_called(settings, glossary):
    seen = []

    class Rec:
        def emit(self, trace, outcomes):
            seen.append((trace.tool, len(outcomes)))

    eng = Engine(FakeAdapter(echo_unchanged), glossary, settings, recorder=Rec())
    await eng.audit([CopyItem(id="1", text="가나")], Tone.FRIENDLY)
    assert seen == [("audit", 1)]


async def test_audit_reports_failed_ids(engine_with):
    eng = engine_with([AdapterError("down")])
    r = await eng.audit([CopyItem(id="1", text="저장"), CopyItem(id="2", text="OK")], Tone.FRIENDLY)
    assert r.failed_ids == ["1"] and r.issue_count == 0


async def test_compact_unchanged_rows_accepted(engine_with):
    raw = json.dumps({"items": [{"id": "1", "changed": False}, {"id": "2", "changed": True, "polished": "줄 삭제", "reason": "명사형"}]}, ensure_ascii=False)
    eng = engine_with([raw])
    r = await eng.audit([CopyItem(id="1", text="이메일"), CopyItem(id="2", text="이 줄을 뺍니다")], Tone.FRIENDLY)
    assert (r.issue_count, r.issues[0].id, r.failed_ids) == (1, "2", [])


async def test_changed_derived_from_polished_when_omitted(engine_with):
    raw = json.dumps({"items": [{"id": "1", "polished": "이메일", "reason": ""}, {"id": "2", "polished": "줄 삭제", "reason": "명사형"}]}, ensure_ascii=False)
    eng = engine_with([raw])
    r = await eng.audit([CopyItem(id="1", text="이메일"), CopyItem(id="2", text="이 줄을 뺍니다")], Tone.FRIENDLY)
    assert (r.issue_count, r.issues[0].id, r.issues[0].suggested, r.failed_ids) == (1, "2", "줄 삭제", [])


async def test_row_without_polished_or_changed_is_repaired(engine_with):
    eng = engine_with([json.dumps({"items": [{"id": "1"}]}), json.dumps({"items": [{"id": "1", "polished": "저장", "reason": ""}]})])
    r = await eng.audit([CopyItem(id="1", text="저장")], Tone.FRIENDLY)
    assert r.failed_ids == [] and r.issue_count == 0 and len(eng.adapter.calls) == 2


async def test_spacing_only_edit_is_not_a_change(engine_with):  # 띄어쓰기만 다른 수정은 고칠 이유가 아니다
    raw = json.dumps({"items": [{"id": "1", "polished": "결제가 끝나면 알려드릴게요.", "reason": "띄어쓰기"}]}, ensure_ascii=False)
    r = await engine_with([raw]).audit([CopyItem(id="1", text="결제가 끝나면 알려 드릴게요.")], Tone.FRIENDLY)
    assert r.issue_count == 0 and r.failed_ids == []


def two_edits():
    return json.dumps({"items": [{"id": "1", "polished": "줄 삭제", "reason": "명사형"}, {"id": "2", "polished": "이메일 주소", "reason": "구체화"}]}, ensure_ascii=False)


ITEMS = [CopyItem(id="1", text="이 줄을 뺍니다"), CopyItem(id="2", text="이메일")]


async def test_verify_reverts_taste_edits(engine_with, settings):
    settings.verify, settings.verify_min_similarity = True, 0.0  # 크기 조건은 별도 테스트
    eng = engine_with([two_edits(), json.dumps({"rules": {"1": 2, "2": 0}})])
    r = await eng.audit(ITEMS, Tone.FRIENDLY)
    assert [i.id for i in r.issues] == ["1"] and r.failed_ids == []
    first, second = eng.adapter.calls
    assert second[0] == first[0]  # 같은 시스템 프롬프트 → KV 캐시 재사용
    assert "이메일 주소" in second[-1]["content"] and "<review>" in second[-1]["content"]


@pytest.mark.parametrize("verdict", ["not json", AdapterError("down")])
async def test_verify_failure_keeps_edits(engine_with, settings, verdict):
    settings.verify = True
    r = await engine_with([two_edits(), verdict]).audit(ITEMS, Tone.FRIENDLY)
    assert [i.id for i in r.issues] == ["1", "2"] and r.failed_ids == []


async def test_verify_skipped_when_nothing_changed(engine_with, settings):
    settings.verify = True
    eng = engine_with([json.dumps({"items": [{"id": "1", "polished": "저장", "reason": ""}]})])
    await eng.audit([CopyItem(id="1", text="저장")], Tone.FRIENDLY)
    assert len(eng.adapter.calls) == 1


async def test_verify_reverts_only_small_edits(engine_with, settings):  # 큰 수정은 검증이 0이라 해도 유지
    settings.verify, settings.verify_min_similarity = True, 0.5
    raw = json.dumps({"items": [{"id": "1", "polished": "줄 삭제", "reason": "r"}, {"id": "2", "polished": "이메일 주소", "reason": "r"}]}, ensure_ascii=False)
    eng = engine_with([raw, json.dumps({"rules": {"1": 0, "2": 0}})])
    outs, _ = await eng.run(ITEMS, Tone.FRIENDLY)
    assert [o.changed for o in outs] == [True, False]
    assert outs[0].verify_rule == "0" and outs[1].proposed == "이메일 주소"


async def test_audit_can_skip_verify_per_call(engine_with, settings):  # 훅: 검수 먼저, 검증은 남는 시간에
    settings.verify = True
    eng = engine_with([two_edits()])
    r = await eng.audit(ITEMS, Tone.FRIENDLY, verify=False)
    assert [i.id for i in r.issues] == ["1", "2"] and len(eng.adapter.calls) == 1


async def test_verify_edits_returns_reverted_ids(engine_with, settings):
    settings.verify_min_similarity = 0.0
    eng = engine_with([json.dumps({"rules": {"1": 2, "2": 0}})])
    edits = [(ITEMS[0], "줄 삭제", "명사형"), (ITEMS[1], "이메일 주소", "구체화")]
    assert await eng.verify_edits(edits, Tone.FRIENDLY) == ["2"]


async def test_engine_result_cache_hits_and_respects_overrides(engine_with):
    one = resp(("1", "button", True, "줄 삭제", "명사형"))
    eng = engine_with([one, one, one])
    r1 = await eng.polish("이 줄을 뺍니다", ComponentType.BUTTON, Tone.FRIENDLY)
    assert r1.changed and r1.stats.llm_calls == 1 and r1.stats.cache_hits == 0

    r2 = await eng.polish("이 줄을 뺍니다", ComponentType.BUTTON, Tone.FRIENDLY)
    assert r2.polished == "줄 삭제" and r2.stats.llm_calls == 0 and r2.stats.cache_hits == 1
    assert len(eng.adapter.calls) == 1

    # Different tone or overrides must miss cache
    r3 = await eng.polish("이 줄을 뺍니다", ComponentType.BUTTON, Tone.B2B)
    assert r3.stats.llm_calls == 1 and r3.stats.cache_hits == 0
    assert len(eng.adapter.calls) == 2

    # use_cache=False always hits the adapter (used by evalrun)
    _, tr = await eng.run([CopyItem(id="1", text="이 줄을 뺍니다", component_type=ComponentType.BUTTON)], Tone.FRIENDLY, use_cache=False)
    assert len(eng.adapter.calls) == 3
    assert not any(s.name == "cache" for s in tr.steps)
