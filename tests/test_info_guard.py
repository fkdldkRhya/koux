"""정보를 지우는 수정은 검증에서 막는다: 괄호 설명, 「」 화면 이름, 부정 표현 (실제 저장소 emma에서 본 실패)."""

import json

import pytest

from fakes import FakeAdapter
from koux.engine import Engine
from koux.types import CopyItem, Tone


def reply(text):
    return json.dumps({"items": [{"id": "1", "polished": text, "reason": "r"}]}, ensure_ascii=False)


async def run_one(settings, glossary, responses, text):
    settings.max_repair = 1
    eng = Engine(FakeAdapter(responses), glossary, settings)
    outs, _ = await eng.run([CopyItem(id="1", text=text)], Tone.B2B)
    return outs[0], eng.adapter.calls


@pytest.mark.parametrize("text,bad", [
    ("협의 승인(승인자·시각을 남김)", "협의 승인"),  # 괄호 설명 삭제
    ("적용하지 않고 닫기", "닫기"),  # 부정이 사라져 뜻이 바뀜
    ("반복 사양으로 연결한 품목입니다. 「연결 해제」로 해제하세요.", "반복 사양으로 연결한 품목입니다. 해제하세요."),  # 화면 이름 삭제
])
async def test_info_drop_is_repaired_then_original_kept(settings, glossary, text, bad):
    out, calls = await run_one(settings, glossary, [reply(bad), reply(bad)], text)
    # 지킬 수정안이 없으면 원문 유지: 검수한 결과지 실패가 아니다
    assert not out.changed and out.polished == text and not out.fallback_reason
    assert "빼지 말고" in calls[1][-1]["content"]


async def test_info_drop_repair_accepted(settings, glossary):
    out, _ = await run_one(settings, glossary, [reply("협의 승인"), reply("협의 승인(승인자와 시각 기록)")], "협의 승인(승인자·시각을 남김)")
    assert out.changed and out.polished == "협의 승인(승인자와 시각 기록)"


@pytest.mark.parametrize("text,good", [
    ("표시할 데이터가 존재하지 않습니다", "데이터 없음"),  # 부정을 다른 말로: 허용
    ("아래 칸에 입력하고 「질문하기」를 누르세요.", "아래 칸에 입력하고 「질문하기」를 클릭하세요."),  # 화면 이름 유지
    ("주소 검색을 쓰려면 승인키를 설정하세요.", "주소 검색을 사용하려면 승인키를 설정하세요."),
])
async def test_edits_that_keep_information_pass(settings, glossary, text, good):
    out, calls = await run_one(settings, glossary, [reply(good)], text)
    assert out.changed and out.polished == good and len(calls) == 1


async def test_middle_dot_is_not_swapped_for_comma(settings, glossary):
    """가운뎃점 나열은 팀이 고른 표기다: 쉼표로 바꾼 수정안은 다시 요청하고, 안 되면 원문 유지 (맞대결 음성 9건 중 5건)."""
    text = "KCS · KDS · 표준품셈을 근거로 답합니다"
    out, calls = await run_one(settings, glossary, [reply("KCS, KDS, 표준품셈을 근거로 답변합니다")] * 2, text)
    assert not out.changed and not out.fallback_reason and "가운뎃점" in calls[1][-1]["content"]
    out, _ = await run_one(settings, glossary, [reply("KCS · KDS · 표준품셈을 근거로 답변합니다")], text)
    assert out.changed
