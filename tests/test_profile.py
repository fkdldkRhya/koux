"""저장소 기존 문구로 프로필(말투·단어·품질·용어 후보)을 만든다."""

import json
import subprocess

from fakes import FakeAdapter, request_items
from koux.engine import Engine
from koux.profile import axis, build_profile, collect_strings, speech_style
from koux.projectcfg import load_project_config


def make_repo(tmp_path, files: dict[str, str]):
    r = tmp_path / "repo"
    r.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=r, check=True)
    for name, body in files.items():
        p = r / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
    return r


def jsx(texts):
    return "".join(f"<p>{t}</p>\n" for t in texts)


def adapter(change_every=0, terms=()):
    """검수 요청은 change_every번째마다 고치고, 용어 요청에는 terms를 답한다."""
    seen = [0]

    def fn(messages):
        content = messages[-1]["content"]
        if "<candidates>" in content:
            return json.dumps({"terms": list(terms)}, ensure_ascii=False)
        if "<review>" in content:
            return json.dumps({"rules": {}})
        out = []
        for i in request_items(messages):
            seen[0] += 1
            new = i["text"] + " 수정" if change_every and seen[0] % change_every == 0 else i["text"]
            out.append({"id": i["id"], "polished": new, "reason": "r" if new != i["text"] else ""})
        return json.dumps({"items": out}, ensure_ascii=False)

    return FakeAdapter(fn)


HAEYO = [f"{n}번 항목을 저장했어요" for n in range(20)]


def test_speech_style():
    assert speech_style("저장했어요") == "haeyo" and speech_style("저장할까요?") == "haeyo"
    assert speech_style("저장했습니다.") == "hapsho" and speech_style("삭제하시겠습니까?") == "hapsho"
    assert speech_style("저장") is None and speech_style("다시 시도하세요") is None  # ~세요는 두 말투 모두에서 쓴다


def test_axis():
    assert axis(["a", "a", "b", None]) == ("a", 2 / 3)
    assert axis([None]) == (None, 0.0)


def test_collect_skips_tests_generated_and_dupes(tmp_path):
    r = make_repo(tmp_path, {"src/A.tsx": jsx(["저장했어요", "저장했어요"]), "src/A.test.tsx": jsx(["테스트 문구예요"]),
                             "src/generated/s.ts": 'export const A = "생성된 문구";\n', "src/B.tsx": jsx(["저장했어요", "취소했어요"])})
    got = collect_strings(r, load_project_config(r))
    assert sorted(t for t, _ in got) == ["저장했어요", "취소했어요"]


async def test_build_profile_scores_and_follows(tmp_path, settings, glossary):
    r = make_repo(tmp_path, {f"src/P{k}.tsx": jsx(HAEYO[k * 5 : k * 5 + 5]) for k in range(4)})
    p = await build_profile(r, load_project_config(r), Engine(adapter(), glossary, settings), settings)
    assert p["strings"] == 20 and p["quality"] == 1.0
    assert p["tone"] == {"value": "friendly", "consistency": 1.0, "follow": 1.0}
    assert 1 <= len(p["samples"]) <= 3


async def test_low_quality_lowers_follow(tmp_path, settings, glossary):
    r = make_repo(tmp_path, {f"src/P{k}.tsx": jsx(HAEYO[k * 5 : k * 5 + 5]) for k in range(4)})
    p = await build_profile(r, load_project_config(r), Engine(adapter(change_every=2), glossary, settings), settings)
    assert p["quality"] == round(0.5 / (1 - settings.profile_fp), 2)
    assert p["tone"]["follow"] < 0.7


async def test_insufficient_strings(tmp_path, settings, glossary):
    r = make_repo(tmp_path, {"src/A.tsx": jsx(HAEYO[:10])})
    eng = Engine(adapter(), glossary, settings)
    p = await build_profile(r, load_project_config(r), eng, settings)
    assert p["insufficient"] and p["strings"] == 10 and eng.adapter.calls == []


async def test_term_candidates_only_from_counted_list(tmp_path, settings, glossary):
    texts = [f"레이저 커팅 {n}건을 접수했어요" for n in range(18)]
    r = make_repo(tmp_path, {f"src/P{k}.tsx": jsx(texts[k * 6 : k * 6 + 6]) for k in range(3)})
    p = await build_profile(r, load_project_config(r), Engine(adapter(terms=["레이저 커팅", "절삭"]), glossary, settings), settings)
    terms = {c["term"]: c for c in p["term_candidates"]}
    assert set(terms) == {"레이저 커팅"} and terms["레이저 커팅"]["files"] == 3 and terms["레이저 커팅"]["count"] == 18


async def test_unreachable_model_raises(tmp_path, settings, glossary):
    import pytest

    from koux.adapters.base import AdapterError
    from koux.profile import ProfileError

    def down(messages):
        raise AdapterError("connection refused")

    r = make_repo(tmp_path, {f"src/P{k}.tsx": jsx(HAEYO[k * 5 : k * 5 + 5]) for k in range(4)})
    with pytest.raises(ProfileError, match="모델에 연결하지 못했어요"):
        await build_profile(r, load_project_config(r), Engine(FakeAdapter(down), glossary, settings), settings)


def test_collect_skips_non_ui_dirs(tmp_path):
    r = make_repo(tmp_path, {"src/A.tsx": jsx(["저장했어요"]), "docs/design/m.js": 'const a = "목업 문구";\n',
                             "scripts/seed.ts": 'const a = "시드 문구";\n', "tools/migrator/c.ts": 'const a = "이관 문구";\n'})
    assert [t for t, _ in collect_strings(r, load_project_config(r))] == ["저장했어요"]


def test_sample_follows_where_copy_lives():
    """문구가 많은 메시지 파일이 작은 파일 여러 개에 밀리지 않는다 (실제 저장소: 메시지 2,321개 중 표본 1개)."""
    from koux.profile import _sample

    strings = [(f"메시지 {i}", "messages.ts") for i in range(60)] + [(f"서버 {i}", f"api/{i}.ts") for i in range(20)]
    picked = _sample(strings, 40)
    assert sum(t.startswith("메시지") for t in picked) >= 25


def test_term_pool_drops_lowercase_code_words():
    """템플릿 문자열 속 HTML(td, class)은 용어가 아니다. 대문자가 있는 영문(EMMA, PCB)과 한글은 남긴다."""
    from koux.profile import _term_pool

    occ = [(f'<td class="x">EMMA 판넬 {i}</td>', f"f{i % 3}.ts") for i in range(6)]
    pool = _term_pool(occ)
    assert "판넬" in pool and "EMMA" in pool
    assert not any(g in pool for g in ("td", "class", "td class"))


def test_endings_measured_per_sentence_kind():
    """저장소마다 끝맺음이 다르다 (emma: 질문 '~할까요?' 89%, 요청 '~하세요' 98%, 세 단어 이상 문구 90%가 문장)."""
    from koux.profile import endings

    texts = ["저장할까요?"] * 6 + ["삭제하시겠습니까?"] + ["다시 입력하세요."] * 5 + ["확인해 주세요"] \
        + ["오늘 할 일이 없습니다."] * 9 + ["저장된 보기 없음 상태"] + ["검색 결과 없음"] + ["저장"]
    e = endings(texts)
    assert e["question"] == {"value": "soft", "share": round(6 / 7, 2), "n": 7}
    assert e["request"] == {"value": "세요", "share": round(5 / 6, 2), "n": 6}
    assert e["sentence"]["value"] == "sentence" and e["sentence"]["n"] == 10  # '저장'(한 단어)은 세지 않음
    assert endings(["저장"]) == {}


async def test_build_profile_has_endings(tmp_path, settings, glossary):
    r = make_repo(tmp_path, {f"src/P{k}.tsx": jsx(HAEYO[k * 5 : k * 5 + 5]) for k in range(4)})
    p = await build_profile(r, load_project_config(r), Engine(adapter(), glossary, settings), settings)
    assert p["endings"]["sentence"] == {"value": "sentence", "share": 1.0, "n": 20}


async def test_profile_records_and_prints_awkward_counts(tmp_path, settings, glossary):
    from io import StringIO
    from rich.console import Console
    from koux.cli import _print_profile

    texts = HAEYO[:18] + ["보일 단위", "담당자 저장(통째로)"]
    r = make_repo(tmp_path, {f"src/P{k}.tsx": jsx(texts[k * 5 : k * 5 + 5]) for k in range(4)})
    p = await build_profile(r, load_project_config(r), Engine(adapter(), glossary, settings), settings)
    assert p["awkward"] == {"ambiguous_adnominal": 1, "colloquial_adverb": 1}

    buf = StringIO()
    con = Console(file=buf, force_terminal=False, width=120)
    _print_profile(con, p, r)
    rendered = buf.getvalue()
    assert "Awkward patterns (2):" in rendered
    assert "colloquial_adverb (1)" in rendered
    assert "ambiguous_adnominal (1)" in rendered
    assert f"sample {p['sample_clean']}/{p['sample_total']} clean" in rendered


def test_term_pool_filters_predicates_and_non_adjacent_bigrams():
    from koux.profile import _term_pool

    occ = [
        ("원판 정보를 찾을 수 없습니다. 다시 입력하세요.", f"f{i % 3}.tsx")
        for i in range(6)
    ] + [
        ("판넬이 등록되지 않습니다. 다른 수량 없음.", f"f{i % 3}.tsx")
        for i in range(6)
    ]
    pool = _term_pool(occ)
    assert "원판" in pool and "판넬" in pool
    for bad in ("입력하세요", "않습니다", "없음", "다른", "찾을", "찾을 없습니다"):
        assert bad not in pool


def test_comment_concepts_rejects_code_noise_and_unbalanced_brackets(tmp_path):
    from koux.profile import _extract_comment_concepts
    from koux.projectcfg import ProjectConfig

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.ts").write_text(
        "\n".join([
            "// 권한: 지표마다 바탕 화면(kpi",
            "// 외주처: outsourcerPartners.candidates(외주 역할) + proc",
            "// 수주: 납기를 shift_days 만큼 미룬다",
            "// 주소: 못 찾으면 null. AddressProviderError",
            "// 판넬: 원판을 절단해 공정을 태우는 작업 단위(생산 기준)",
        ]) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "skip.ts").write_text("// 공정: 도구 폴더의 주석은 제외해야 한다\n", encoding="utf-8")

    cfg = ProjectConfig(root=tmp_path)
    got = _extract_comment_concepts(tmp_path, cfg, ["권한", "외주처", "수주", "주소", "판넬", "공정"])
    assert got == {"판넬": "원판을 절단해 공정을 태우는 작업 단위(생산 기준)"}



def test_nouns_ending_in_yo_are_not_haeyo():
    """'필요'·'중요'는 명사다: 해요체로 읽으면 합쇼체 저장소에서 '재결재 필요'를 말투 위반으로 짚는다 (emma 훅 실행에서 본 오탐)."""
    for t in ("재결재 필요", "확인 필요", "매우 중요", "주요", "개요", "소요"):
        assert speech_style(t) is None, t
    assert speech_style("필요해요") == "haeyo"


def test_confirm_question_is_not_a_style_mismatch():
    """'~할까요?'는 합쇼체 화면에서도 쓰는 확인 질문이다(끝맺음 축에서 따로 잰다): 말투 위반으로 짚지 않는다."""
    from koux.profile import off_style

    assert not off_style("{name}을(를) 삭제할까요?", "hapsho") and not off_style("덮어쓸까요", "hapsho")
    assert off_style("저장에 실패했어요.", "hapsho") and off_style("삭제하시겠습니까?", "haeyo")
    assert not off_style("저장했습니다.", "hapsho") and not off_style("저장", "hapsho") and not off_style("저장했어요", None)
