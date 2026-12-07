import io
import json

import pytest
from rich.console import Console

from koux.recorder import Recorder
from koux.trace import Trace
from koux.types import ItemOutcome


@pytest.fixture
def trace_outcomes():
    t = Trace(client="abcd", tool="audit")
    t.add("assemble", messages=[{"role": "system", "content": "SYSTEM_PROMPT_MARK"}])
    t.add("call", raw="RAW_MARK")
    outs = [
        ItemOutcome(id="1", original="이 줄을 뺍니다", polished="줄 삭제", changed=True, reason="버튼은 명사형"),
        ItemOutcome(id="2", original="이메일", polished="이메일", changed=False),
    ]
    return t, outs


def _run(level, trace_outcomes, path=None):
    out = io.StringIO()
    Recorder(level, Console(file=out, width=200), path).emit(*trace_outcomes)
    return out.getvalue()


def test_quiet_prints_nothing_for_requests(trace_outcomes):
    assert _run("quiet", trace_outcomes) == ""


def test_info_one_line(trace_outcomes):
    s = _run("info", trace_outcomes)
    assert s.count("\n") == 1 and "1/2 changed" in s and "EDIT" in s and "abcd" in s and "audit" in s


def test_info_hides_item_diff(trace_outcomes):
    assert "이 줄을 뺍니다" not in _run("info", trace_outcomes)


def test_debug_shows_item_diff(trace_outcomes):
    s = _run("debug", trace_outcomes)
    assert "이 줄을 뺍니다" in s and "줄 삭제" in s and "버튼은 명사형" in s
    assert "SYSTEM_PROMPT_MARK" not in s


def test_trace_shows_prompt_and_raw(trace_outcomes):
    s = _run("trace", trace_outcomes)
    assert "SYSTEM_PROMPT_MARK" in s and "RAW_MARK" in s


def test_jsonl_written(tmp_path, trace_outcomes):
    p = tmp_path / "logs" / "k.jsonl"
    _run("quiet", trace_outcomes, p)
    rec = json.loads(p.read_text().splitlines()[0])
    assert rec["client"] == "abcd" and rec["outcomes"][0]["polished"] == "줄 삭제"
    assert rec["request_id"] and isinstance(rec["steps"], list)


def test_polish_summary_shows_text():
    t = Trace(client="local", tool="polish")
    s = io.StringIO()
    Recorder("info", Console(file=s, width=200), None).emit(t, [ItemOutcome(id="1", original="이 줄을 뺍니다", polished="줄 삭제", changed=True)])
    assert '"이 줄을 뺍니다" → "줄 삭제"' in s.getvalue()


def test_fallback_warns_in_info():
    t = Trace(client="local", tool="audit")
    s = io.StringIO()
    Recorder("info", Console(file=s, width=200), None).emit(t, [ItemOutcome(id="1", original="가", polished="가", changed=False, fallback_reason="model_unavailable: x")])
    out = s.getvalue()
    assert "WARN" in out and "fallback" in out


def test_info_shows_tokens_and_calls():
    from koux.trace import StepRecord

    t = Trace(client="team", tool="polish")
    t.steps.append(StepRecord("call", 1000.0, {"attempt": 0, "usage": {"prompt_tokens": 1200, "completion_tokens": 50, "total_tokens": 1250}}))
    t.steps.append(StepRecord("call", 1000.0, {"attempt": "verify", "usage": {"prompt_tokens": 1100, "completion_tokens": 20, "total_tokens": 1120}}))
    s = io.StringIO()
    Recorder("info", Console(file=s, width=200), None).emit(t, [ItemOutcome(id="1", original="원문", polished="교정", changed=True)])
    out = s.getvalue()
    assert "2,370 tok" in out and "35.0 tok/s" in out and "2 calls" in out


def test_info_shows_gate_skip():
    from koux.trace import StepRecord

    t = Trace(client="team", tool="polish")
    t.steps.append(StepRecord("gate", 12.0, {"checked": 1, "skipped": 1, "to_model": 0, "threshold": 0.7, "scores": {"1": 0.08}}))
    s = io.StringIO()
    Recorder("info", Console(file=s, width=200), None).emit(t, [ItemOutcome(id="1", original="저장했어요.", polished="저장했어요.", changed=False)])
    out = s.getvalue()
    assert "PASS" in out and "gate skip" in out


def test_info_shows_cache_hit_and_kv_cached():
    from koux.trace import StepRecord

    t_hit = Trace(client="team", tool="polish")
    t_hit.steps.append(StepRecord("cache", 0.2, {"hits": 1, "misses": 0}))
    s1 = io.StringIO()
    Recorder("info", Console(file=s1, width=200), None).emit(t_hit, [ItemOutcome(id="1", original="원문", polished="교정", changed=True)])
    assert "cache hit" in s1.getvalue()

    t_kv = Trace(client="team", tool="polish")
    t_kv.steps.append(
        StepRecord(
            "call",
            500.0,
            {"attempt": 0, "usage": {"prompt_tokens": 2000, "cached_tokens": 1800, "completion_tokens": 25, "total_tokens": 2025}},
        )
    )
    s2 = io.StringIO()
    Recorder("info", Console(file=s2, width=200), None).emit(t_kv, [ItemOutcome(id="1", original="원문", polished="교정", changed=True)])
    assert "90% kv-cached" in s2.getvalue()
