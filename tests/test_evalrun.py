"""배치 모드 평가: 훅과 같은 조건(톤별 묶음, auto 컴포넌트)에서 품질·지연을 잰다."""

import asyncio
import json

from fakes import FakeAdapter, replacer, request_items
from koux.engine import Engine
from koux.evalrun import run_eval
from koux.types import Tone


def write(tmp_path, rows):
    p = tmp_path / "e.jsonl"
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return p


def row(i, text, label, tone="friendly"):
    r = {"id": str(i), "text": text, "component_type": "button", "tone": tone, "label": label}
    if label == "keep":
        r["expected"] = text
    return r


def tone_of(messages) -> str:
    return messages[-1]["content"].split("(")[1].split(")")[0]


def test_batch_mode_groups_by_tone_and_chunks(tmp_path, settings, glossary):
    adapter = FakeAdapter(replacer({}))
    eng = Engine(adapter, glossary, settings)
    rows = [row(1, "가", "keep"), row(2, "나", "keep", "b2b"), row(3, "다", "keep"), row(4, "라", "keep", "b2b"), row(5, "마", "keep")]
    asyncio.run(run_eval(eng, write(tmp_path, rows), Tone.FRIENDLY, batch=2))
    calls = [(tone_of(m), [i["text"] for i in request_items(m)]) for m in adapter.calls]
    assert sorted(calls) == [("b2b", ["나", "라"]), ("friendly", ["가", "다"]), ("friendly", ["마"])]


def test_recall_overcorrection_and_unreviewed(tmp_path, settings, glossary):
    settings.max_repair = 0
    base = replacer({"고칠1": ("고침", "r"), "유지": ("바꿈", "r")})

    def respond(messages):  # "실패"는 응답에서 빼서 missing_id 폴백을 만든다
        data = json.loads(base(messages))
        data["items"] = [r for r in data["items"] if r["polished"] != "실패"]
        return json.dumps(data, ensure_ascii=False)

    eng = Engine(FakeAdapter(respond), glossary, settings)
    rows = [row(1, "고칠1", "change"), row(2, "고칠2", "change"), row(3, "유지", "keep"), row(4, "실패", "keep")]
    rep = asyncio.run(run_eval(eng, write(tmp_path, rows), Tone.FRIENDLY, batch=4))
    assert (rep.recalled, rep.change_total) == (1, 2)
    assert (rep.overcorrections, rep.keep_total) == (1, 2)
    assert rep.unreviewed == 1 and rep.parse_failures == 1


def test_repeat_reports_flipping_items(tmp_path, settings, glossary):
    flip = iter([True, False, True])

    def respond(messages):
        items = request_items(messages)
        ch = next(flip)
        return json.dumps({"items": [{"id": i["id"], "changed": ch, "polished": "바꿈" if ch else i["text"], "reason": ""} for i in items]}, ensure_ascii=False)

    eng = Engine(FakeAdapter(respond), glossary, settings)
    rep = asyncio.run(run_eval(eng, write(tmp_path, [row(1, "가", "keep")]), Tone.FRIENDLY, repeat=3))
    assert len(rep.rows) == 3 and rep.flips == ["1"]


def test_call_latencies_and_seconds_per_item(tmp_path, settings, glossary):
    adapter = FakeAdapter(replacer({}))
    eng = Engine(adapter, glossary, settings)
    rows = [row(i, f"문구{i}", "keep") for i in range(5)]
    rep = asyncio.run(run_eval(eng, write(tmp_path, rows), Tone.FRIENDLY, batch=2))
    assert len(rep.call_seconds) == len(adapter.calls) == 3
    assert rep.seconds_per_item >= 0 and rep.call_p95 >= rep.call_p50 >= 0


def test_auto_component_sends_auto(tmp_path, settings, glossary):
    adapter = FakeAdapter(replacer({}))
    eng = Engine(adapter, glossary, settings)
    asyncio.run(run_eval(eng, write(tmp_path, [row(1, "가", "keep")]), Tone.FRIENDLY, auto_component=True))
    assert request_items(adapter.calls[0])[0]["component_type"] == "auto"


def test_label_derived_from_expected_for_dev_set(tmp_path, settings, glossary):
    eng = Engine(FakeAdapter(replacer({"이 줄을 뺍니다": ("줄 삭제", "r")})), glossary, settings)
    rows = [{"id": "1", "text": "이 줄을 뺍니다", "component_type": "button", "expected": "줄 삭제"}]
    rep = asyncio.run(run_eval(eng, write(tmp_path, rows), Tone.FRIENDLY))
    assert (rep.recalled, rep.change_total, rep.exact_match) == (1, 1, 1)


def test_shuffle_mixes_batches_deterministically(tmp_path, settings, glossary):
    rows = [row(i, f"유지{i}", "keep") for i in range(10)] + [row(i + 10, f"고칠{i}", "change") for i in range(10)]
    p = write(tmp_path, rows)

    def batches(seed):
        adapter = FakeAdapter(replacer({}))
        asyncio.run(run_eval(Engine(adapter, glossary, settings), p, Tone.FRIENDLY, batch=5, shuffle=seed))
        return [[i["text"] for i in request_items(m)] for m in adapter.calls]

    first = batches(1)
    assert first == batches(1) and first != batches(None)
    assert any({t[:2] for t in b} == {"유지", "고칠"} for b in first)
