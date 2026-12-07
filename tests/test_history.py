"""팀이 커밋 기록에서 반복해 바꿔 온 표현을 배운다: 3번 이상, 반대 방향이 드문 낱말 교체만."""

import json
import subprocess

from fakes import FakeAdapter
from koux.engine import Engine
from koux.history import apply_replacements, replacements
from koux.projectcfg import ProjectConfig, load_project_config, project_overrides
from koux.types import CopyItem, Tone


def commit(repo, files: dict[str, str], msg="c"):
    for name, body in files.items():
        p = repo / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-qm", msg], cwd=repo, check=True, capture_output=True)


def repo_with(tmp_path, before: list[str], after: list[str]):
    r = tmp_path / "repo"
    r.mkdir()
    for args in (["init", "-q"], ["config", "user.email", "t@t"], ["config", "user.name", "t"]):
        subprocess.run(["git", *args], cwd=r, check=True, capture_output=True)
    src = lambda xs: "".join(f'export const M{i} = "{t}";\n' for i, t in enumerate(xs))
    commit(r, {"src/messages.ts": src(before)})
    commit(r, {"src/messages.ts": src(after)})
    return r


def test_replacements_need_three_uses_and_one_direction(tmp_path):
    before = ["값을 넣으세요.", "이름을 넣으세요.", "코드를 넣으세요", "역할을 고르세요.", "팀을 고르세요.", "된 값", "한 값", "된 것", "한 것", "된 줄", "한 줄"]
    after = ["값을 입력하세요.", "이름을 입력하세요.", "코드를 입력하세요", "역할을 선택하세요.", "팀을 선택하세요.", "한 값", "된 값", "한 것", "된 것", "한 줄", "된 줄"]
    r = repo_with(tmp_path, before, after)
    assert replacements(r, load_project_config(r)) == {"넣으세요": "입력하세요"}  # 고르세요는 2번, 된↔한은 양방향


def test_replacements_outside_git_is_empty(tmp_path):
    assert replacements(tmp_path, ProjectConfig(root=tmp_path)) == {}


def test_apply_replacements_whole_words_only():
    rules = {"넣으세요": "입력하세요", "줄이": "행이"}
    assert apply_replacements("숫자를 넣으세요.", rules) == "숫자를 입력하세요."
    assert apply_replacements("줄이 없습니다", rules) == "행이 없습니다"
    assert apply_replacements("글자 수를 줄이세요", rules) == "글자 수를 줄이세요"  # 낱말 일부는 건드리지 않는다
    assert apply_replacements("값을 {n}개 넣으세요!", rules) == "값을 {n}개 입력하세요!"


def test_overrides_carry_replacements_and_speech_style():
    auto = {"strings": 100, "quality": 0.9, "tone": {"value": "b2b", "consistency": 0.95, "follow": 0.86},
            "replacements": {"넣으세요": "입력하세요", "고르세요": "선택하세요"}}
    p = project_overrides(ProjectConfig(root=".", auto=auto, ignore_terms=["고르세요"]))["project"]
    assert p["replacements"] == {"넣으세요": "입력하세요"} and p["speech_style"] == "hapsho"
    # 사람이 톤을 직접 정했으면 자동 말투로 게이트를 건너뛰지 않는다. 약한 관례도 마찬가지
    assert "speech_style" not in project_overrides(ProjectConfig(root=".", tone=Tone.FRIENDLY, auto=auto))["project"]
    weak = {**auto, "tone": {"value": "b2b", "consistency": 0.6, "follow": 0.5}}
    assert "speech_style" not in project_overrides(ProjectConfig(root=".", auto=weak))["project"]


async def test_engine_applies_team_replacement_without_model(settings, glossary):
    eng = Engine(FakeAdapter([]), glossary, settings)
    outs, _ = await eng.run([CopyItem(id="1", text="숫자를 넣으세요."), CopyItem(id="2", text="글자 수를 줄이세요")], Tone.B2B,
                            overrides={"project": {"replacements": {"넣으세요": "입력하세요", "줄이": "행이"}}})
    assert outs[0].changed and outs[0].polished == "숫자를 입력하세요." and "팀" in outs[0].reason
    assert eng.adapter.calls == [] or all("넣으세요" not in json.dumps(c, ensure_ascii=False) for c in eng.adapter.calls)


def test_word_still_common_in_current_copy_is_not_a_team_rule(tmp_path):
    before = ["적층 1", "적층 2", "적층 3", "값을 넣으세요.", "이름을 넣으세요.", "코드를 넣으세요"]
    after = ["사양 1", "사양 2", "사양 3", "값을 입력하세요.", "이름을 입력하세요.", "코드를 입력하세요"]
    r = repo_with(tmp_path, before, after)
    current = ["적층 구성", "적층 순서", "적층 두께", "적층 없음", "값을 입력하세요."]
    assert replacements(r, load_project_config(r), current=current) == {"넣으세요": "입력하세요"}


def test_edit_examples_are_short_real_pairs(tmp_path):
    from koux.history import edit_examples

    before = ["값을 넣으세요.", "이름을 넣으세요.", "코드를 넣으세요", "역할을 고르세요.", "getUserName 값을 넣으세요 그리고 아주 긴 문장이라서 예시로 쓰기에는 적절하지 않은 문구입니다"]
    after = ["값을 입력하세요.", "이름을 입력하세요.", "코드를 입력하세요", "역할을 선택하세요.", "getUserName 값을 입력하세요 그리고 아주 긴 문장이라서 예시로 쓰기에는 적절하지 않은 문구입니다"]
    r = repo_with(tmp_path, before, after)
    ex = edit_examples(r, load_project_config(r))
    assert ["값을 넣으세요.", "값을 입력하세요."] in ex and ["역할을 고르세요.", "역할을 선택하세요."] in ex
    assert len(ex) == 2  # 교체 유형마다 하나, 길거나 코드가 섞인 문구는 빼고


def test_edit_examples_reach_the_prompt(glossary):
    from koux.glossary import merge_glossary
    from koux.prompt import MaskedItem, build_messages
    from koux.types import ComponentType

    auto = {"strings": 100, "quality": 0.9, "edit_examples": [["생산 중단을 풉니다.", "생산 중단을 해제합니다."]]}
    over = project_overrides(ProjectConfig(root=".", auto=auto))
    user = build_messages([MaskedItem("1", "저장", ComponentType.BUTTON, None)], Tone.B2B, merge_glossary(glossary, over))[1]["content"]
    assert "'생산 중단을 풉니다.' → '생산 중단을 해제합니다.'" in user and "같은 방향" in user


def test_particle_only_changes_are_not_word_rules(tmp_path):
    """'숫자' → '숫자를'은 낱말을 바꾼 게 아니라 조사를 붙인 것이다: 규칙으로 삼으면 '숫자 입력'까지 고친다."""
    before = ["숫자 저장", "숫자 입력", "숫자 확인", "값을 넣으세요", "이름을 넣으세요", "코드를 넣으세요"]
    after = ["숫자를 저장", "숫자를 입력", "숫자를 확인", "값을 입력하세요", "이름을 입력하세요", "코드를 입력하세요"]
    r = repo_with(tmp_path, before, after)
    assert replacements(r, load_project_config(r)) == {"넣으세요": "입력하세요"}


def test_punctuation_the_team_is_removing(tmp_path):
    """많이 남아 있어도 팀이 지워 가는 문장부호(emma의 줄표: 지움 17 · 넣음 6)는 '일부러 쓰는 부호'가 아니다."""
    from koux.history import punct_dropped

    before = [f"값 {i} — 저장" for i in range(6)] + ["가 · 나", "다 라"]
    after = [f"값 {i}: 저장" for i in range(6)] + ["가 나", "다 · 라"]
    r = repo_with(tmp_path, before, after)
    assert punct_dropped(r, load_project_config(r)) == ["—"]
