"""프로젝트 규칙(용어·금지어·관례)이 엔진까지 가고, 보호 용어는 검증에서 강제된다."""

import json
from pathlib import Path

from fakes import FakeAdapter
from koux.engine import Engine
from koux.glossary import merge_glossary
from koux.projectcfg import MAX_TERMS, ProjectConfig, effective_tone, project_overrides
from koux.prompt import MaskedItem, build_messages
from koux.server.app import MAX_OVERRIDES_BYTES
from koux.types import ComponentType, CopyItem, Tone

LASER = {"project": {"terms": ["레이저 커팅"]}}


def reply(text):
    return json.dumps({"items": [{"id": "1", "polished": text, "reason": "r"}]}, ensure_ascii=False)


async def run_one(settings, glossary, responses, text, overrides=LASER):
    eng = Engine(FakeAdapter(responses), glossary, settings)
    outs, _ = await eng.run([CopyItem(id="1", text=text)], Tone.FRIENDLY, overrides=overrides)
    return outs[0], eng.adapter.calls


async def test_dropped_term_is_repaired_then_kept(settings, glossary):
    settings.max_repair = 1
    eng = Engine(FakeAdapter([reply("절삭을 시작할게요"), reply("절삭을 시작할게요")]), glossary, settings)
    r = await eng.audit([CopyItem(id="1", text="레이저 커팅을 시작합니다")], Tone.FRIENDLY, overrides=LASER)
    # 원문 유지는 검수한 결과다: 미검수(failed)로 보면 훅이 재시도하고 "검수하지 못했어요" 경고를 낸다
    assert r.issues == [] and r.failed_ids == []
    assert "용어 '레이저 커팅'" in eng.adapter.calls[1][-1]["content"]


async def test_term_kept_with_spacing_or_particle_passes(settings, glossary):
    out, calls = await run_one(settings, glossary, [reply("레이저커팅을 시작할게요")], "레이저 커팅을 시작합니다")
    assert out.changed and len(calls) == 1


async def test_absent_term_not_checked(settings, glossary):
    out, calls = await run_one(settings, glossary, [reply("저장했어요")], "저장했습니다")
    assert out.changed and len(calls) == 1


def test_project_block_in_user_message_not_system(glossary):
    items = [MaskedItem("1", "저장", ComponentType.BUTTON, None)]
    plain = build_messages(items, Tone.FRIENDLY, glossary)
    g = merge_glossary(glossary, {"project": {"terms": ["레이저 커팅"], "avoid": {"절삭": "레이저 커팅"}, "guidance": ["해요체로 쓴다"], "samples": ["저장했어요"]}})
    ruled = build_messages(items, Tone.FRIENDLY, g)
    assert ruled[0] == plain[0]
    user = ruled[1]["content"]
    assert all(s in user for s in ("레이저 커팅", "절삭", "해요체로 쓴다", "저장했어요"))
    assert user.index("레이저 커팅") < user.index("<items>")


def auto(tone="friendly", follow=0.9, strings=100, terms=()):
    return {"strings": strings, "quality": 0.9, "tone": {"value": tone, "consistency": 0.95, "follow": follow},
            "term_candidates": [{"term": t, "files": 3, "count": 5} for t in terms]}


def test_project_overrides_upper_wins_and_caps():
    cfg = ProjectConfig(root=Path("."), tone=Tone.B2B, terms=[f"용어{i}" for i in range(40)],
                        ignore_terms=["후보B"], auto=auto(terms=["후보A", "후보B"]))
    assert effective_tone(cfg, Tone.FRIENDLY) == Tone.B2B
    terms = project_overrides(cfg)["project"]["terms"]
    assert len(terms) == MAX_TERMS and "후보B" not in terms
    big = ProjectConfig(root=Path("."), terms=["아주 긴 서비스 용어 이름" * 3] * 100, auto=auto(terms=[f"후보{i}" for i in range(100)]))
    assert len(json.dumps(project_overrides(big), ensure_ascii=False).encode()) < MAX_OVERRIDES_BYTES


def test_auto_tone_used_only_when_strong():
    root = Path(".")
    assert effective_tone(ProjectConfig(root=root, auto=auto("b2b", 0.75)), Tone.FRIENDLY) == Tone.B2B
    # 약하게(0.4~0.7)도 목표 톤은 관례 쪽: 관례에 맞는 문구를 다른 말투로 바꾸면 안 된다 (실제 저장소 emma: 합쇼체 0.94, follow 0.51)
    assert effective_tone(ProjectConfig(root=root, auto=auto("b2b", 0.51)), Tone.FRIENDLY) == Tone.B2B
    assert effective_tone(ProjectConfig(root=root, auto=auto("b2b", 0.39)), Tone.FRIENDLY) == Tone.FRIENDLY
    assert effective_tone(ProjectConfig(root=root, auto=auto("b2b", 0.9, strings=10)), Tone.FRIENDLY) == Tone.FRIENDLY
    assert project_overrides(ProjectConfig(root=root)) is None


def test_hook_job_carries_project_rules(tmp_path, settings, monkeypatch):
    import subprocess

    import koux.hooks.core as core
    from koux.hooks import worker
    from koux.hooks.agents.base import EditedFile, EditEvent

    r = tmp_path / "repo"
    r.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=r, check=True)
    (r / ".koux.yaml").write_text("terms: [레이저 커팅]\n", encoding="utf-8")
    (r / "A.tsx").write_text("<p>레이저 커팅을 시작합니다</p>\n", encoding="utf-8")
    monkeypatch.setattr(core, "spawn_worker", lambda jp: None)
    core.handle_edit(EditEvent("claude", "s1", r, [EditedFile(r / "A.tsx", None)]), settings)
    (job,) = (worker.load_job(p) for p in (settings.home / "jobs").glob("*.json"))
    assert job["overrides"]["project"]["terms"] == ["레이저 커팅"]


def test_word_guidance_particle():
    # 단일 단어일 때는 받침에 맞는 조사('이라는'/'라는')를 쓰고, 여러 단어는 한 줄로 묶어 guidance[:8] 잘림을 막는다
    single_a = project_overrides(ProjectConfig(root=Path("."), auto={**auto(), "words": {"수정": 0.8}}))["project"]["guidance"]
    single_b = project_overrides(ProjectConfig(root=Path("."), auto={**auto(), "words": {"업로드": 0.8}}))["project"]["guidance"]
    assert any("'수정'이라는" in x for x in single_a) and any("'업로드'라는" in x for x in single_b)
    many_words = {w: 0.9 for w in ("삭제", "수정", "업로드", "다운로드", "로그인", "설정", "검색", "가져오기", "보내기")}
    ends = {"question": {"value": "soft", "share": 1.0, "n": 20}, "request": {"value": "세요", "share": 0.99, "n": 50},
            "sentence": {"value": "sentence", "share": 0.95, "n": 100}}
    g = project_overrides(ProjectConfig(root=Path("."), auto={**auto(), "endings": ends, "words": many_words}))["project"]["guidance"]
    text = "\n".join(g)
    assert len(g) <= 8
    assert all(f"'{w}'" in text for w in many_words)


def test_auto_candidates_and_concepts_not_auto_injected():
    cfg = ProjectConfig(
        root=Path("."),
        auto={
            **auto(terms=["입력하세요", "않습니다", "공정"]),
            "concepts": {"공정": "외주처(바꿈. null = 외주처 없음)"},
        },
    )
    proj = project_overrides(cfg)["project"]
    assert "terms" not in proj
    assert "concepts" not in proj

    cfg_confirmed = ProjectConfig(
        root=Path("."),
        terms=["공정", "판넬"],
        concepts={"공정": "PCB 제조 단계"},
        auto=cfg.auto,
    )
    proj2 = project_overrides(cfg_confirmed)["project"]
    assert proj2["terms"] == ["공정", "판넬"]
    assert proj2["concepts"] == {"공정": "PCB 제조 단계"}



async def test_verify_keeps_edit_that_replaces_avoided_word(settings, glossary):
    """검증 패스는 금지어 목록을 모른다: 금지어를 대체어로 바꾼 수정은 '원문에 문제 없음(0)'이어도 되돌리지 않는다 (실제 모델에서 확인한 실패)."""
    settings.verify, settings.verify_min_similarity = True, 0.0
    eng = Engine(FakeAdapter([reply("레이저 커팅 경로를 확인합니다"), json.dumps({"rules": {"1": 0}})]), glossary, settings)
    outs, _ = await eng.run([CopyItem(id="1", text="절삭 경로를 확인합니다")], Tone.B2B,
                            overrides={"project": {"avoid": {"절삭": "레이저 커팅"}}})
    assert outs[0].changed and outs[0].polished == "레이저 커팅 경로를 확인합니다"


def test_ending_guidance_follows_measured_endings():
    ends = {"question": {"value": "soft", "share": 0.89, "n": 27}, "request": {"value": "세요", "share": 0.98, "n": 310},
            "sentence": {"value": "sentence", "share": 0.9, "n": 1300}}
    g = project_overrides(ProjectConfig(root=Path("."), auto={**auto("b2b", 0.68), "endings": ends}))["project"]["guidance"]
    text = "\n".join(g)
    assert "'~할까요?'" in text and "'~하세요'" in text and "명사형" in text
    # 표본이 적거나(5개 미만) 품질을 곱한 값이 약하면 지침을 내지 않는다
    few = {"question": {"value": "formal", "share": 1.0, "n": 3}}
    g = project_overrides(ProjectConfig(root=Path("."), auto={**auto("b2b", 0.68), "endings": few}))["project"].get("guidance", [])
    assert not any("습니까" in x for x in g)
    weak = {"request": {"value": "주세요", "share": 0.4, "n": 50}}  # 0.4 × 품질 0.9 < 0.4
    g = project_overrides(ProjectConfig(root=Path("."), auto={**auto("b2b", 0.68), "endings": weak}))["project"].get("guidance", [])
    assert not any("주세요" in x for x in g)
