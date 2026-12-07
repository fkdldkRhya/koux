"""팀 탐지기: 이 팀이 과거에 고친 문구와 그대로 둔 문구를 가르는 작은 분류기. 일반 게이트가 모르는 팀 기준을 본다."""

import json

from fakes import FakeAdapter, request_items
from koux.engine import Engine
from koux.teamgate import MIN_POSITIVES, TeamGate, length_matched, train
from koux.types import CopyItem, Tone

NOUNS = ["값", "이름", "코드", "역할", "수량", "단가", "모델", "공정", "거래처", "사양", "날짜", "번호"]
NOUNS = [f"{a}{n}" for a in NOUNS for n in ("", " 목록", " 기준", " 유형", " 구분", " 상태", " 정보")]
OLD = [f"{a}{j} {v}" for a in NOUNS for j, v in (("을", "넣으세요."), ("를", "고르세요."), ("은", "고칠 수 없습니다."))]
KEPT = [f"{a}{j} {v}" for a in NOUNS for j, v in (("을", "입력하세요."), ("를", "선택하세요."), ("은", "수정할 수 없습니다."))]


def test_learns_what_this_team_edits():
    g = train(OLD, KEPT)
    hi, lo = g.score(["담당자를 넣으세요.", "담당자를 입력하세요."])
    assert hi > 0.7 > 0.3 > lo


def test_too_little_history_gives_no_gate():
    assert train(OLD[: MIN_POSITIVES - 1], KEPT) is None


def test_save_load_roundtrip(tmp_path):
    g = train(OLD, KEPT)
    g.save(tmp_path / "g.json")
    assert TeamGate.load(tmp_path / "g.json").score(["담당자를 넣으세요."]) == g.score(["담당자를 넣으세요."])
    assert TeamGate.load(tmp_path / "missing.json") is None


def test_negatives_are_length_matched():
    """고친 문구는 길고 안 고친 문구는 짧은 라벨이 많다: 길이를 맞추지 않으면 '긴 문구'만 배운다 (실측: 길이만으로 AUC 0.89)."""
    pos = ["가" * 30] * 5 + ["나" * 10] * 5
    pool = [c * n for n in range(1, 60) for c in "다라마바"]
    neg = length_matched(pos, pool, per=2)
    assert len(neg) == 20 and all(abs(len(t) - 30) <= 2 or abs(len(t) - 10) <= 2 for t in neg)


class LowGate:
    def score_batch(self, items):
        return [0.0 for _ in items]


async def test_engine_routes_team_hits_past_the_generic_gate(settings, glossary):
    def fn(messages):
        return json.dumps({"items": [{"id": i["id"], "polished": i["text"].replace("넣으세요", "입력하세요"), "reason": "r"} for i in request_items(messages)]}, ensure_ascii=False)

    settings.verify = False
    eng = Engine(FakeAdapter(fn), glossary, settings, gate=LowGate(), team_gate=train(OLD, KEPT))
    outs, _ = await eng.run([CopyItem(id="1", text="담당자를 넣으세요."), CopyItem(id="2", text="담당자를 입력하세요.")], Tone.B2B, use_cache=False)
    assert outs[0].polished == "담당자를 입력하세요." and not outs[1].changed
    assert "담당자를 입력하세요." not in json.dumps([request_items(c) for c in eng.adapter.calls], ensure_ascii=False)


async def test_init_trains_and_engine_loads_team_gate(tmp_path, settings, glossary):
    import subprocess

    from koux.cli import build_engine
    from koux.profile import build_profile
    from koux.projectcfg import load_project_config
    from koux.teamgate import gate_path

    r = tmp_path / "repo"
    r.mkdir()
    for args in (["init", "-q"], ["config", "user.email", "t@t"], ["config", "user.name", "t"]):
        subprocess.run(["git", *args], cwd=r, check=True, capture_output=True)
    src = lambda xs: "".join(f'export const M{i} = "{t}";\n' for i, t in enumerate(xs))
    for body in (src(OLD + KEPT[:0]), src(KEPT)):  # 한 번에 전부 고친 커밋
        (r / "messages.ts").write_text(body, encoding="utf-8")
        (r / "kept.ts").write_text(src([t.replace("입력", "등록").replace("선택", "지정").replace("수정", "변경") for t in KEPT] * 1), encoding="utf-8")
        subprocess.run("git add -A && git commit -qm c", shell=True, cwd=r, check=True, capture_output=True)

    def fn(messages):
        content = messages[-1]["content"]
        if "<candidates>" in content:
            return json.dumps({"terms": []})
        return json.dumps({"items": [{"id": i["id"], "polished": i["text"], "reason": ""} for i in request_items(messages)]}, ensure_ascii=False)

    cfg = load_project_config(r)
    prof = await build_profile(r, cfg, Engine(FakeAdapter(fn), glossary, settings), settings)
    assert prof["team_gate"]["positives"] >= MIN_POSITIVES and gate_path(settings.home, cfg.root).exists()
    assert build_engine(settings, cfg, quiet=True).team_gate is not None
    assert build_engine(settings, None, quiet=True).team_gate is None
