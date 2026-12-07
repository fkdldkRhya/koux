import json
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from koux.cli import app
from koux.engine import Engine, _choppy_fragment
from koux.hooks.extract import extract_strings
from koux.naturalness import detect_awkward, detect_ux_advisories
from koux.profile import _extract_comment_concepts, _extract_product_summary
from koux.projectcfg import ProjectConfig, project_overrides
from koux.prompt import MaskedItem, build_messages
from koux.types import ComponentType, CopyItem, Tone
from fakes import FakeAdapter


def reply(polished: str, reason: str = "개선") -> str:
    return json.dumps({"items": [{"id": "1", "polished": polished, "reason": reason}]})


@pytest.mark.parametrize("text,expected_kind", [
    ("LiDAR 판정·비전·BIM 차이는 주행 세션의 파일이 있어야 돌아갑니다.", "dev_predicate"),
    ("회사에 없는 기본 공정 「${p.name}」을 더함(공정번호 10)", "dev_predicate"),
    ("사용자에게 확인 요청 — 승인을 기다립니다", "dev_predicate"),
    ("모두 준비됨 — 점검 범위를 고르고 지점을 만드세요", "dev_predicate"),
])
def test_detect_awkward_catches_dev_predicates(text, expected_kind):
    kinds = {m.kind for m in detect_awkward(text, ComponentType.AUTO)}
    assert expected_kind in kinds


@pytest.mark.parametrize("clean", [
    "이전 화면으로 돌아갑니다.",
    "홈으로 돌아갑니다.",
    "두 숫자를 더함",
    "협의 승인(승인자·시각을 남김)",
    "결제 카드의 유효기간이 지났어요. 다른 카드를 등록해 주세요.",
    "로그인 세션이 만료되었습니다. 다시 로그인해 주세요.",
])
def test_detect_awkward_does_not_false_positive_on_natural_korean(clean):
    assert detect_awkward(clean, ComponentType.AUTO) == []


def test_detect_awkward_catches_three_item_unspaced_middot():
    kinds = {m.kind for m in detect_awkward("LiDAR 판정·비전·BIM 차이는 파일이 필요합니다.", ComponentType.AUTO)}
    assert "ai_punctuation" in kinds


def test_choppy_fragment_guard_and_repair(settings, glossary):
    assert _choppy_fragment("모두 준비됨 — 점검 범위를 고르고 지점을 만드세요", "모두 준비됨. 점검 범위를 고르고 지점을 설정하세요.") == "모두 준비됨."
    assert _choppy_fragment("모두 준비됨 — 점검 범위를 고르고 지점을 만드세요", "준비가 모두 완료되었습니다. 점검 범위를 선택하고 측정 지점을 생성하세요.") is None


async def test_engine_repairs_choppy_fragment(settings, glossary):
    settings.max_repair = 1
    eng = Engine(
        FakeAdapter([
            reply("모두 준비됨. 점검 범위를 고르고 측정 지점을 생성하세요.", "줄표 정리"),
            reply("준비가 모두 완료되었습니다. 점검 범위를 선택하고 측정 지점을 생성하세요.", "문장 흐름 개선"),
        ]),
        glossary,
        settings,
    )
    outs, _ = await eng.run([CopyItem(id="1", text="모두 준비됨 — 점검 범위를 고르고 지점을 만드세요", component_type=ComponentType.AUTO)], Tone.B2B)
    assert outs[0].changed and outs[0].polished.startswith("준비가 모두 완료되었습니다.")
    assert "짧은 명사형 조각('모두 준비됨.')" in eng.adapter.calls[1][-1]["content"]


def test_detect_ux_advisories_business_logic_and_controls():
    # 1) 카드 + 구 ERP 문맥
    advs = detect_ux_advisories(
        "카드 작업방법에 가장 많이 쓴 고정 문구 「${workMethod}」",
        context="[파일: processes.ts · 내부 도구·이관 로그]\n// 구 ERP는 공정 칸이 없고 카드 줄에 문구를 넣었다\nworkMethod",
    )
    assert any(a.term == "카드" and "사양카드" in a.suggestion for a in advs)

    # 2) 동적 변수 뒤 고정 조사
    advs2 = detect_ux_advisories("회사에 없는 기본 공정 「${p.name}」을 더함")
    assert any("조사" in a.reason or "받침" in a.suggestion for a in advs2)

    # 3) BIM 차이 + JOB_KO 참고 라벨 + 주행 세션
    advs3 = detect_ux_advisories(
        "LiDAR 판정·비전·BIM 차이는 주행 세션의 파일이 있어야 돌아갑니다.",
        context='[파일: App.tsx · 화면 UI]\n참고 라벨(JOB_KO): measure: "LiDAR 판정", bim_diff: "BIM 차이 탐지"',
    )
    terms = {a.term for a in advs3}
    assert "주행 세션" in terms and "BIM 차이" in terms
    assert any("BIM 차이 탐지" in a.suggestion for a in advs3 if a.term == "BIM 차이")

    # 4) 프로젝트 concepts 매칭
    advs4 = detect_ux_advisories("지점을 만드세요", concepts={"지점": "로봇 측정 지점 — '측정 지점'으로 표기"})
    assert any(a.term == "지점" and "측정 지점" in a.suggestion for a in advs4)

    # 5) 정상 UI 문구에는 오탐 없음
    assert detect_ux_advisories("결제 카드의 유효기간이 지났어요.") == []
    assert detect_ux_advisories("로그인 세션이 만료되었습니다.") == []
    assert detect_ux_advisories("측정 지점을 생성하세요.") == []


def test_extract_strings_enriches_surface_and_label_map():
    ui_src = '''const JOB_KO = { measure: "LiDAR 판정", bim_diff: "BIM 차이 탐지" };
export function App() {
  return (
    <div>
      <h3>작업 목록</h3>
      {["measure", "bim_diff"].map((k) => <button>{JOB_KO[k]}</button>)}
      <p>LiDAR 판정·비전·BIM 차이는 주행 세션의 파일이 있어야 돌아갑니다.</p>
    </div>
  );
}'''
    founds = extract_strings(Path("web/src/App.tsx"), ui_src)
    target = next(f for f in founds if "주행 세션" in f.text)
    assert target.surface == "web_ui"
    assert "[파일: App.tsx · 화면 UI]" in target.context
    assert "참고 라벨(JOB_KO):" in target.context and "BIM 차이 탐지" in target.context

    mig_src = '''export function run() {
  issue("기본값으로 채움", "process", key, "workMethod", "CODE", `카드 작업방법에 가장 많이 쓴 고정 문구 「${workMethod}」`);
}'''
    mf = extract_strings(Path("emma-migrator/src/transform/gpn/processes.ts"), mig_src)[0]
    assert mf.surface == "internal_tool"
    assert "내부 도구·이관 로그" in mf.context


def test_product_and_concepts_extract_and_prompt(tmp_path, glossary):
    (tmp_path / "README.md").write_text("# EMMA\n\nPCB 제조 공장을 위한 MES/ERP 생산 관리 플랫폼입니다.\n", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src/mapping.ts").write_text("// 카드 → 구 ERP의 생산 사양카드(작업지시서)\nexport const x = 1;\n", encoding="utf-8")
    assert "PCB 제조 공장" in (_extract_product_summary(tmp_path) or "")
    cfg = ProjectConfig(root=tmp_path)
    concepts = _extract_comment_concepts(tmp_path, cfg, ["카드"])
    assert concepts == {"카드": "구 ERP의 생산 사양카드(작업지시서)"}

    cfg2 = ProjectConfig(root=tmp_path, product="PCB 제조 MES", concepts={"카드": "구 ERP 사양카드"})
    over = project_overrides(cfg2)
    assert over and over["project"]["product"] == "PCB 제조 MES" and over["project"]["concepts"] == {"카드": "구 ERP 사양카드"}

    from koux.glossary import merge_glossary

    g2 = merge_glossary(glossary, over)
    msgs = build_messages([MaskedItem("1", "카드 작업방법", ComponentType.AUTO, None)], Tone.B2B, g2)
    assert "제품/도메인: PCB 제조 MES" in msgs[-1]["content"]
    assert "도메인 용어 의미: '카드'=구 ERP 사양카드" in msgs[-1]["content"]


async def test_engine_audit_advise_pass(settings, glossary):
    eng = Engine(
        FakeAdapter([
            reply("카드 작업방법에 가장 많이 쓴 고정 문구 '⟦0⟧'", "낫표 제거"),
            json.dumps({"advice": [{"id": "1", "recommended": "구 ERP 사양카드에서 가장 많이 쓰인 문구('⟦0⟧')를 기본 제조사양으로 적용", "why": "코드 맥락상 구 ERP 사양카드"}]}),
        ]),
        glossary,
        settings,
    )
    res = await eng.audit(
        [CopyItem(id="1", text="카드 작업방법에 가장 많이 쓴 고정 문구 「${workMethod}」", component_type=ComponentType.AUTO, context="workMethod / 구 ERP")],
        Tone.B2B,
        verify=False,
        advise=True,
    )
    assert res.issue_count == 1
    assert len(res.advisories) == 1
    assert "구 ERP 사양카드" in res.advisories[0].suggestion
    assert "${workMethod}" in res.advisories[0].suggestion


def test_cli_audit_command_json(tmp_path, settings, glossary):
    target = tmp_path / "Panel.tsx"
    target.write_text('export function Panel() { return <p>모두 준비됨 — 점검 범위를 고르고 지점을 만드세요</p>; }\n', encoding="utf-8")
    fake_engine = Engine(
        FakeAdapter([reply("점검 준비가 완료되었습니다. 점검 범위를 선택하고 측정 지점을 생성하세요.", "줄표·동사 다듬기")]),
        glossary,
        settings,
    )
    runner = CliRunner()
    with patch("koux.cli.Settings", return_value=settings), patch("koux.cli.build_engine", return_value=fake_engine):
        r = runner.invoke(app, ["audit", str(target), "--json"])
    assert r.exit_code == 0, r.output
    data = json.loads(r.output)
    assert data["checked_count"] == 1
    assert data["issue_count"] == 1
    assert data["issues"][0]["suggested"].startswith("점검 준비가 완료되었습니다.")
    assert any(a["term"] == "지점" for a in data["advisories"])


def test_compact_context_preserves_short_and_condenses_code():
    from koux.prompt import _compact_context

    assert _compact_context("삭제 확인 모달") == "삭제 확인 모달"
    raw = (
        "[파일: App.tsx · 화면 UI]\n"
        '참고 라벨(JOB_KO): measure: "LiDAR 판정", bim_diff: "BIM 차이 탐지"\n'
        'export function App() {\n  const x = { a: 1 };\n  return <p>테스트</p>;\n}'
    )
    compacted = _compact_context(raw)
    assert compacted is not None
    assert "[파일: App.tsx · 화면 UI]" in compacted
    assert "BIM 차이 탐지" in compacted
    assert "export function" not in compacted and len(compacted) <= 180

