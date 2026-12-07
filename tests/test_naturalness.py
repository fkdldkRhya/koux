"""어색한 한국어 조어 탐지, 의미 보존 가드(_info_dropped / do_not_conflate), 식별자·힌트 전달 검증."""

import json

import pytest

from fakes import FakeAdapter
from koux.engine import Engine, _concept_conflated, _info_dropped
from koux.naturalness import count_awkward, detect_awkward, format_hint
from koux.prompt import MaskedItem, build_messages
from koux.types import ComponentType, CopyItem, Tone


def reply(text: str, reason: str = "r") -> str:
    return json.dumps({"items": [{"id": "1", "polished": text, "reason": reason}]}, ensure_ascii=False)


# ── 어색한 한국어 조어 탐지기 ─────────────────────────────────────


@pytest.mark.parametrize("text,comp,expected_kinds", [
    ("담당자 저장(통째로)", ComponentType.API_DOC, {"colloquial_adverb"}),
    ("담당자 저장(통째로)(B03)", ComponentType.API_DOC, {"colloquial_adverb"}),
    ("보일 단위(공통코드 단위 이름, 코드가 없으면 단위 글자)", ComponentType.API_DOC, {"ambiguous_adnominal", "everyday_for_term"}),
    ("찾는 칸(쉼표로, 비우면 통합검색 칸)", ComponentType.API_DOC, {"missing_predicate", "ambiguous_adnominal", "everyday_for_term"}),
    ("날짜 꼴", ComponentType.API_DOC, {"everyday_for_term"}),
    ("고를 값", ComponentType.LABEL, {"ambiguous_adnominal"}),
    ("넣을 값", ComponentType.LABEL, {"ambiguous_adnominal"}),
    ("십진 글자", ComponentType.API_DOC, {"everyday_for_term"}),
    ("찾는 값(쉼표로, 비우면 전체 조회)", ComponentType.API_DOC, {"ambiguous_adnominal", "missing_predicate"}),
])
def test_detect_awkward_catches_coinages(text, comp, expected_kinds):
    found = detect_awkward(text, comp)
    assert expected_kinds <= {m.kind for m in found}
    hint = format_hint(text, comp)
    assert hint is not None and "의심 표현 검토:" in hint


def test_detect_awkward_hint_wording_preserves_domain():
    # 찾는 값(query:keywords)은 '필드'가 아니라 '검색값/검색어' 방향을 안내해야 한다
    h_val = format_hint("찾는 값(쉼표로, 비우면 전체 조회)", ComponentType.API_DOC)
    assert h_val is not None and "검색값" in h_val and "필드" not in h_val
    h_unit = format_hint("보일 단위(공통코드 단위 이름, 코드가 없으면 단위 글자)", ComponentType.API_DOC)
    assert h_unit is not None and "원본 단위" in h_unit and "단위 문자열" not in h_unit
    # '원 단위 글자'처럼 '<단위> 단위 글자' 문맥은 '원본 단위'가 아니라 '~ 단위 문자열'만 안내한다
    h_won = format_hint("원화 금액(원 단위 글자)", ComponentType.API_DOC)
    assert h_won is not None and "단위 문자열" in h_won and "원본 단위" not in h_won
    # '쓰는 곳'(usedFor)은 '입력란' 한쪽만 강요하지 않고 '사용처·적용 위치'를 함께 안내한다
    h_used = format_hint("쓰는 곳", ComponentType.LABEL)
    assert h_used is not None and "사용처" in h_used


@pytest.mark.parametrize("text,comp", [
    ("적용하지 않고 닫기", ComponentType.BUTTON),
    ("가져온 사양서의 모델 줄 수", ComponentType.API_DOC),
    ("끝 수량이 시작 수량보다 커야 합니다.", ComponentType.ERROR),
    ("아래 칸에 입력하고 '질문하기'를 누르세요.", ComponentType.GENERAL),
    ("보이는 항목만 내보내기", ComponentType.BUTTON),
    ("결재 차례", ComponentType.LABEL),
    ("담당자 목록 전체 교체(B03)", ComponentType.API_DOC),
    ("표시 단위(공통코드 단위명, 없으면 원본 단위)", ComponentType.API_DOC),
    ("검색 대상 필드(쉼표로 구분, 비우면 통합검색 기본 필드)", ComponentType.API_DOC),
    ("파일 찾기", ComponentType.BUTTON),
    # 리뷰 대조군: 자연스러운 UI 문장·라벨에는 오탐하지 않는다
    ("찾는 항목이 없습니다.", ComponentType.EMPTY_STATE),
    ("찾는 항목이 없습니다.", ComponentType.AUTO),
    ("폴더를 통째로 삭제합니다.", ComponentType.MODAL_BODY),
    ("영문 글자와 숫자를 조합해 주세요.", ComponentType.GENERAL),
    ("원본 글자 크기", ComponentType.LABEL),
    ("검색 칸에 입력하세요.", ComponentType.GENERAL),
    ("검색 칸에 입력하세요.", ComponentType.AUTO),
    ("목록에 보일 항목을 선택하세요.", ComponentType.GENERAL),
    ("고를 항목이 없어요.", ComponentType.EMPTY_STATE),
    ("금액 칸", ComponentType.LABEL),  # api_doc 전용 규칙은 일반 UI 라벨에 강제하지 않음
])
def test_detect_awkward_ignores_natural_korean(text, comp):
    assert detect_awkward(text, comp) == []
    assert format_hint(text, comp) is None


def test_count_awkward_aggregates_by_kind():
    counts = count_awkward(["담당자 저장(통째로)", "보일 단위", "적용하지 않고 닫기", "찾는 항목이 없습니다."])
    assert counts == {"colloquial_adverb": 1, "ambiguous_adnominal": 1}


# ── 의미 보존 가드 (_info_dropped & _concept_conflated) ────────────


@pytest.mark.parametrize("original,good", [
    # 괄호를 본문으로 자연스럽게 녹여도 핵심 의미가 살아 있으면 통과
    ("담당자 저장(통째로)", "담당자 목록 전체 교체"),
    ("담당자 저장(통째로)", "담당자 일괄 저장"),
    ("담당자 저장(통째로)(B03)", "담당자 목록 전체 교체(B03)"),
    ("협의 승인(승인자·시각을 남김)", "승인자와 시각을 남겨 협의 승인"),
    ("보일 단위(공통코드 단위 이름, 코드가 없으면 단위 글자)", "표시 단위(공통코드 단위명, 미등록 시 원본 단위)"),
    ("보일 단위(공통코드 단위 이름, 코드가 없으면 단위 글자)", "화면에 표시할 단위입니다. 공통코드 단위 이름을 쓰고 없으면 원본 단위를 표시합니다."),
    ("찾는 칸(쉼표로, 비우면 통합검색 칸)", "검색 대상 필드(쉼표로 구분, 비우면 통합검색 기본 필드)"),
    ("찾는 칸(쉼표로, 비우면 통합검색 칸)", "검색 대상 필드(쉼표로 구분, 생략 시 통합 검색)"),
    ("최대 업로드(3개)", "최대 3개 업로드"),
    ("보이는 항목만 내보내기", "표시된 항목만 내보내기"),
])
def test_info_dropped_allows_unwrapped_or_paraphrased_meaning(original, good):
    assert _info_dropped(original, good) is None


@pytest.mark.parametrize("original,bad", [
    ("담당자 저장(통째로)", "담당자 저장"),  # 범위 표지 삭제
    ("담당자 저장(통째로)(B03)", "담당자 목록 전체 교체"),  # 코드 토큰 (B03) 삭제
    ("협의 승인(승인자·시각을 남김)", "협의 승인"),  # 괄호 내용어 삭제
    ("보일 단위(공통코드 단위 이름, 코드가 없으면 단위 글자)", "표시 단위"),  # 괄호·조건 삭제
    ("찾는 칸(쉼표로, 비우면 통합검색 칸)", "검색 대상 필드(쉼표로 구분)"),  # 비우면 기본 동작 조건 삭제
    ("적용하지 않고 닫기", "변경 내용 저장 후 닫기"),  # 부정 삭제
    # 짧은 수치·단위·약어·예시 괄호 삭제 방지 (HEAD 대비 회귀 방지)
    ("최대 업로드(3개)", "최대 업로드"),
    ("대기 시간(10분)", "대기 시간"),
    ("금액(원)", "금액"),
    ("버전(v2)", "버전"),
    ("입력(예: abc)", "입력"),
    # 범위 한정어('~만') 삭제 방지
    ("보이는 항목만 내보내기", "내보내기"),
    # 「...」 안 리터럴 오타 방지 (문장 앞부분에 같은 단어가 있어도 괄호 안 변형을 잡아야 함)
    ("가져오기가 바꾼 것은 「가져오기」", "가져오기가 바꾼 것은 「가저오기」"),
])
def test_info_dropped_catches_real_loss(original, bad):
    assert _info_dropped(original, bad) is not None


def test_concept_conflated_catches_action_swap(glossary):
    assert _concept_conflated("적용하지 않고 닫기", "저장하지 않고 닫기", glossary.do_not_conflate) == ("적용", "저장")
    assert _concept_conflated("임시저장", "제출하기", glossary.do_not_conflate) == ("임시저장", "제출")
    assert _concept_conflated("계정 비활성화", "계정 삭제", glossary.do_not_conflate) == ("비활성화", "삭제")
    assert _concept_conflated("문서 보관", "문서 삭제", glossary.do_not_conflate) == ("보관", "삭제")
    assert _concept_conflated("기기 연결 해제", "기기 삭제", glossary.do_not_conflate) == ("연결 해제", "삭제")
    assert _concept_conflated("로그아웃할까요?", "탈퇴할까요?", glossary.do_not_conflate) == ("로그아웃", "탈퇴")
    assert _concept_conflated("폴더 복사", "폴더 이동", glossary.do_not_conflate) == ("복사", "이동")
    assert _concept_conflated("적용하지 않고 닫기", "적용 없이 닫기", glossary.do_not_conflate) is None
    assert _concept_conflated("이 작업은 취소될 수 없습니다.", "되돌릴 수 없어요.", glossary.do_not_conflate) is None


async def test_engine_repairs_and_keeps_original_on_concept_conflation(settings, glossary):
    settings.max_repair = 1
    eng = Engine(FakeAdapter([reply("저장하지 않고 닫기"), reply("저장하지 않고 닫기")]), glossary, settings)
    outs, _ = await eng.run([CopyItem(id="1", text="적용하지 않고 닫기", component_type=ComponentType.BUTTON)], Tone.B2B)
    assert not outs[0].changed and outs[0].polished == "적용하지 않고 닫기" and not outs[0].fallback_reason
    assert "다른 동작인 '저장'" in eng.adapter.calls[1][-1]["content"]


async def test_engine_passes_identifier_and_hint_and_protects_awkward_fix_in_verify(settings, glossary):
    settings.verify, settings.verify_min_similarity = True, 0.0
    eng = Engine(
        FakeAdapter([reply("표시 단위(공통코드 단위명, 없으면 원본 단위)", "어색한 조어 수정"), json.dumps({"rules": {"1": 0}})]),
        glossary,
        settings,
    )
    outs, _ = await eng.run(
        [CopyItem(id="1", text="보일 단위(공통코드 단위 이름, 코드가 없으면 단위 글자)", component_type=ComponentType.API_DOC, identifier="unitName")],
        Tone.B2B,
    )
    first_user = eng.adapter.calls[0][-1]["content"]
    assert '"identifier": "unitName"' in first_user
    assert '"hint": "의심 표현 검토:' in first_user
    assert "항목 목록 전체 교체" in first_user  # api_doc 예시 선택
    # 탐지된 조어를 해소한 수정안은 검증 패스가 0을 주더라도 유지된다
    assert outs[0].changed and outs[0].polished == "표시 단위(공통코드 단위명, 없으면 원본 단위)"


def test_prompt_renders_keep_contrast_example(glossary):
    from koux.glossary import Example, merge_glossary

    g = merge_glossary(glossary, {"examples": [Example(bad="적용하지 않고 닫기", good="적용하지 않고 닫기", reason="자연스러움", component="button").model_dump()]})
    msgs = build_messages([MaskedItem("1", "저장", ComponentType.BUTTON, None)], Tone.B2B, g, max_examples=6)
    assert "적용하지 않고 닫기 → (원문 유지)" in msgs[-1]["content"]


def test_particle_only_edit_guard_and_conditional_guidance(glossary):
    from koux.engine import _particle_only_edit

    assert _particle_only_edit("끝 수량이 시작 수량보다 커야 합니다.", "끝 수량은 시작 수량보다 커야 합니다.")
    assert _particle_only_edit("보험 계약을 해지하시겠습니까?", "보험 계약 해지하시겠습니까?")
    assert not _particle_only_edit("파일를 저장했어요", "파일을 저장했어요")  # 받침 오류 교정은 허용
    assert not _particle_only_edit("비밀번호가 변경했습니다", "비밀번호를 변경했습니다")  # 격조사(이/가→을/를) 교정은 허용
    assert not _particle_only_edit("선택한 항목이 삭제합니다", "선택한 항목을 삭제합니다")  # 격조사 교정은 허용
    assert not _particle_only_edit("계정이 삭제되었습니다", "계정을 삭제했어요")

    # 일반 UI 배치는 api_doc·hint 안내를 시스템/유저 프롬프트에 넣지 않는다
    ui_msgs = build_messages([MaskedItem("1", "저장", ComponentType.BUTTON, None)], Tone.B2B, glossary)
    assert "api_doc" not in ui_msgs[0]["content"] and "추가 안내:" not in ui_msgs[1]["content"]
    api_msgs = build_messages([MaskedItem("1", "담당자 저장(통째로)", ComponentType.API_DOC, None, "SaveContacts")], Tone.B2B, glossary)
    assert "api_doc" in api_msgs[1]["content"] and "identifier" in api_msgs[1]["content"]


async def test_engine_blocks_hallucinated_code_token(settings, glossary):
    from koux.engine import _hallucinated_code

    assert _hallucinated_code("품목 목록 저장(한꺼번에)", "품목 목록 전체 교체(B03)") == "(B03)"
    assert _hallucinated_code("담당자 저장(통째로)(B03)", "담당자 목록 전체 교체(B03)") is None

    settings.max_repair = 1
    settings.verify = False
    eng = Engine(
        FakeAdapter([reply("품목 목록 전체 교체(B03)"), reply("품목 목록 전체 교체")]),
        glossary,
        settings,
    )
    outs, _ = await eng.run(
        [CopyItem(id="1", text="품목 목록 저장(한꺼번에)", component_type=ComponentType.API_DOC)],
        Tone.B2B,
    )
    assert "원문에 없는 코드 '(B03)'" in eng.adapter.calls[1][-1]["content"]
    assert outs[0].changed and outs[0].polished == "품목 목록 전체 교체"


def test_standalone_tongjjaero_and_verify_api_doc_guidance(glossary):
    from koux.prompt import build_verify_messages

    assert _info_dropped("폴더를 통째로 삭제합니다.", "폴더 삭제됨") == "통째로"
    assert _info_dropped("폴더를 통째로 삭제합니다.", "폴더 전체를 삭제합니다.") is None

    # UI 검증 프롬프트에는 api_doc 안내가 붙지 않고, api_doc 검증에만 붙는다
    ui_verify = build_verify_messages([(MaskedItem("1", "파일 찾기", ComponentType.BUTTON, None), "파일 선택", "r")], Tone.B2B, glossary)
    assert "api_doc" not in ui_verify[1]["content"]
    api_verify = build_verify_messages(
        [(MaskedItem("1", "등록된 단위 이름이 없으면 원본 단위를 표시합니다.", ComponentType.API_DOC, None, "unitName"), "등록된 단위 이름이 없으면 원본 단위를 표시", "r")],
        Tone.B2B,
        glossary,
    )
    assert "api_doc" in api_verify[1]["content"] and "~합니다." in api_verify[1]["content"]


def test_p0_info_guards_paren_dup_middot_and_mothae():
    # 1) 본문에도 나온 도메인 단어가 괄호 안이나 괄호 해제 과정에서 통째로 빠지면 차단
    assert _info_dropped("수주 합계 = 원화 금액 + Tool 비용(금액 칸)", "수주 합계 = 원화 금액 + Tool 비용(필드)") == "(금액 칸)"
    assert _info_dropped("수주 합계 = 원화 금액 + Tool 비용(금액 칸)", "수주 합계 = 원화 금액 + Tool 비용 필드") == "(금액 칸)"
    assert _info_dropped("수주 합계 = 원화 금액 + Tool 비용(금액 칸)", "수주 합계 = 원화 금액 + Tool 비용(금액 필드)") is None
    # 2) '못해' 부정 누락 차단
    assert _info_dropped("공정을 찾지 못해 뺀 줄 수", "공정을 찾아 뺀 줄 수") == "못해"
    # 3) 3항 이상 ' · ' 열거를 쉼표·문장으로 풀어내는 것은 허용하되, 항목 자체를 통째로 빼면 차단
    orig_list = "다른 수주와 함께 투입한 재투입 · R 카드가 이미 공정에 들어감 · 재투입 사양서가 이미 확정됨"
    bad_dropped = "다른 수주와 함께 투입한 재투입, R 카드가 이미 공정에 들어감"
    good_comma = "다른 수주와 함께 투입한 재투입, R 카드가 이미 공정에 들어감, 재투입 사양서가 이미 확정됨"
    assert _info_dropped(orig_list, bad_dropped) is not None
    assert _info_dropped(orig_list, good_comma) is None
    assert _info_dropped("파일 · 폴더 선택", "파일·폴더 선택") is None
    # 4) '금액 칸' 힌트는 앞 단어를 살리도록 안내
    h_amt = format_hint("수주 합계 = 원화 금액 + Tool 비용(금액 칸)", ComponentType.API_DOC)
    assert h_amt is not None and "앞 단어를 살려" in h_amt


def test_p0_prompt_separates_b2b_sentence_policy_and_verify_context(glossary):
    from koux.glossary import merge_glossary
    from koux.prompt import build_verify_messages

    g = merge_glossary(glossary, {
        "project": {
            "terms": ["외주처"],
            "guidance": [
                "완결된 문장 문구는 명사형 대신 서술형 문장 그대로 유지한다.",
                "이 프로젝트는 '수정'이라는 단어를 쓴다. 같은 뜻의 다른 단어로 바꾸지 않는다.",
            ],
        }
    })
    # sentence=sentence 관례가 있으면 명사형 축약 예시('데이터 없음')를 제외한다
    ui_msgs = build_messages([MaskedItem("1", "변경 기록이 없습니다", ComponentType.AUTO, None)], Tone.B2B, g)
    assert "→ 데이터 없음" not in ui_msgs[1]["content"]
    assert "변경 기록이 없습니다. → (원문 유지)" in ui_msgs[1]["content"]

    # 일반 UI 배치에 힌트만 있어도 api_doc 예시를 끌어오지 않는다
    hint_ui = build_messages([MaskedItem("1", "쓰는 곳", ComponentType.LABEL, None, None, "의심 표현 검토: '쓰는 곳'")], Tone.B2B, glossary)
    assert "항목 목록 전체 교체" not in hint_ui[1]["content"]

    # api_doc 전용 배치에서는 UI 어미 관례를 빼고 용어·단어 규칙만 남긴다
    api_msgs = build_messages([MaskedItem("1", "외주처 목록", ComponentType.API_DOC, None, "partners")], Tone.B2B, g)
    assert "외주처" in api_msgs[1]["content"] and "'수정'이라는" in api_msgs[1]["content"]
    assert "서술형 문장 그대로 유지" not in api_msgs[1]["content"]

    # verify 프롬프트는 UI 프로젝트 규칙을 포함하고, api_doc 전용 검증에서는 UI 어미 관례를 뺀다
    v_msgs = build_verify_messages(
        [(MaskedItem("1", "변경 기록이 없습니다", ComponentType.AUTO, None), "변경 기록 없음", "간결하게")],
        Tone.B2B,
        g,
    )
    assert "서술형 문장 그대로 유지" in v_msgs[1]["content"]
    v_api = build_verify_messages(
        [(MaskedItem("1", "외주처 목록", ComponentType.API_DOC, None, "partners"), "외주처", "간결하게")],
        Tone.B2B,
        g,
    )
    assert "외주처" in v_api[1]["content"] and "서술형 문장 그대로 유지" not in v_api[1]["content"]


async def test_p0_verify_rule5_and_sentence_shrink_revert(settings, glossary):
    settings.verify, settings.verify_min_similarity = True, 0.8

    # rule 5(의미 훼손·과축약)는 유사도가 낮고 awkward를 없앴더라도 무조건 복구한다
    eng5 = Engine(
        FakeAdapter([reply("공정 없음(created 일 때)"), json.dumps({"rules": {"1": 5}})]),
        glossary,
        settings,
    )
    outs5, _ = await eng5.run(
        [CopyItem(id="1", text="공정을 찾지 못해 뺀 줄 수(created 일 때)", component_type=ComponentType.API_DOC)],
        Tone.B2B,
    )
    assert not outs5[0].changed and outs5[0].verify_rule == "5"

    # sentence=sentence 프로젝트에서 문장→명사형 축약이 rule 0 또는 번역투 오판 rule 1이면 복구한다
    for vrule, orig, shrunk in [
        (0, "변경 기록이 없습니다", "변경 기록 없음"),
        (1, "원판은 최대 5개까지 선택할 수 있습니다.", "원판 최대 5개 선택 가능"),
    ]:
        eng0 = Engine(
            FakeAdapter([reply(shrunk), json.dumps({"rules": {"1": vrule}})]),
            glossary,
            settings,
        )
        outs0, _ = await eng0.run(
            [CopyItem(id="1", text=orig)],
            Tone.B2B,
            overrides={"project": {"guidance": ["완결된 문장 문구는 명사형 대신 서술형 문장 그대로 유지한다."]}},
        )
        assert not outs0[0].changed and outs0[0].polished == orig


@pytest.mark.parametrize("text", [
    "3D 메시를 만드는 중입니다 — 2D와 주행은 지금 쓸 수 있습니다.",
    "절곡 (기본 — 단가표 우선 적용)",
    "반복 사양으로 연결한 품목입니다. 「연결 해제」로 해제하세요.",
    "먼저 《사용 시 유의사항》을 읽고 동의해 주세요.",
    "비밀번호 · 프로필 · 보안 설정은 drvalue IAM에서 관리합니다.",
    "투입일 폭은 115 로 레거시(100)와 다르다 · 업데이트는 레거시 180 그대로",
    "가스 · 소재 단가",
    "불량 유형·발생공정·외주처·담당자",
])
def test_detect_ai_punctuation_catches_dashes_quotes_and_middot(text):
    kinds = {m.kind for m in detect_awkward(text, ComponentType.GENERAL)}
    assert "ai_punctuation" in kinds


@pytest.mark.parametrize("text", [
    "디알밸류는 「개인정보 보호법」 등 관계 법령을 준수합니다.",
    "「전기통신사업법」에 따른 기간통신사업자",
    "{from}–{to} / 총 {total}건",
    "__PH_0__–__PH_1__ / 총 __PH_2__건",
    "—(작업이 삭제됨)",
    "{month}월 ›",
    "협의 승인(승인자·시각을 남김)",
    "초안 · 저장됨",
    "표준값 유지 {standardCount}종 · 사용자 수정 {modifiedCount}종 · 검토 필요 {laterCount}",
    "지상 __PH_0__층 · __PH_1__㎡",
])
def test_detect_ai_punctuation_ignores_legitimate_symbols(text):
    assert [m for m in detect_awkward(text, ComponentType.GENERAL) if m.kind == "ai_punctuation"] == []


async def test_leaked_identifier_and_proper_noun_guards(settings, glossary):
    from koux.engine import _leaked_identifier

    assert _leaked_identifier("저장 뒤 회사 정보 줄 버전", "저장 시 회사 정보 버전(number)", "version (number)") == "(number)"
    assert _leaked_identifier("금 조건 단가가 있다", "usesGold: 금 조건 단가가 있습니다", "usesGold") == "usesGold"
    assert _leaked_identifier("원 카드 id", "원 카드 ID", "cardId") is None

    # 고유명사(Bori) 삭제 및 기술 코드(KIT/PNL 등) 변형 차단, 일반 영문(Error) 허용
    assert _info_dropped("오늘 회사의 Bori 질문 한도를 넘었습니다.", "오늘 질문 한도를 초과했습니다.") == "Bori"
    assert _info_dropped("오늘 회사의 Bori 질문 한도를 넘었습니다.", "오늘 Bori 질문 한도를 초과했습니다.") is None
    assert _info_dropped("Error가 발생했습니다.", "오류가 발생했습니다.") is None
    assert _info_dropped("PCS/KIT·KIT/PNL·PNL/STH·PCS/STH 모두 0", "PCS/KIT, PNL/PNL, STH/PCS 모두 0") == "KIT/PNL"
    assert _info_dropped("PCS/KIT·KIT/PNL·PNL/STH·PCS/STH 모두 0", "PCS/KIT, KIT/PNL, PNL/STH, PCS/STH 모두 0") is None

    # 꺾쇠/낫표를 작은따옴표로 벗기면 통과하되 안쪽 이름 자체를 지우면 차단
    assert _info_dropped("「연결 해제」로 해제하세요.", "'연결 해제'로 해제하세요.") is None
    assert _info_dropped("《사용 시 유의사항》을 읽고 동의하세요.", "'사용 시 유의사항'을 읽고 동의하세요.") is None
    assert _info_dropped("《사용 시 유의사항》을 읽고 동의하세요.", "내용을 읽고 동의하세요.") == "사용 시 유의사항"

    # 엔진이 identifier/타입 누출을 감지해 재요청 후 교정한다
    settings.max_repair = 1
    settings.verify = False
    eng = Engine(
        FakeAdapter([reply("저장 후 회사 정보 버전(number)"), reply("저장 후 회사 정보 버전")]),
        glossary,
        settings,
    )
    outs, _ = await eng.run(
        [CopyItem(id="1", text="저장 뒤 회사 정보 줄 버전", component_type=ComponentType.API_DOC, identifier="version (number)")],
        Tone.B2B,
    )
    assert "수정문에 직접 쓰지 마세요" in eng.adapter.calls[1][-1]["content"]
    assert outs[0].changed and outs[0].polished == "저장 후 회사 정보 버전"


@pytest.mark.parametrize("text,expected_kind", [
    ("엑세스 권한이 필요합니다.", "ortho_typo"),
    ("저장이 됬습니다.", "ortho_typo"),
    ("파일 갯수를 확인하세요.", "ortho_typo"),
    ("파랑색 아이콘을 선택하세요.", "ortho_typo"),
    ("삭제 하시겠습니까?", "spacing_typo"),
    ("문의 하기", "spacing_typo"),
    ("청소중", "spacing_typo"),
    ("로딩중...", "spacing_typo"),
    ("{{provider}}로 로그인", "dynamic_particle"),
    ("{name} (으)로 변경", "dynamic_particle"),
    ("당신의 주문 내역이 성공적으로 저장되었습니다.", "translationese"),
    ("삭제된 문서는 복구될 수 없습니다.", "translationese"),
    ("비밀번호에 대한 변경을 진행합니다.", "translationese"),
    ("설정  저장", "punctuation_typo"),
    ("설치되어 있어요..", "punctuation_typo"),
    ("다음 항목을 확인하세요.:", "punctuation_typo"),
    ("모니터링이 현재 없어요,", "punctuation_typo"),
    ("저렴한 요금 (느림) - 가끔 차단될 수 있어요)", "punctuation_typo"),
    ("서버가 작동하면 표시할 거에요.", "ortho_typo"),
    ("정상 값 이에요!", "ortho_typo"),
    ("모니터링 추가r", "ortho_typo"),
    ("클릭시 삭제됩니다.", "spacing_typo"),
    ("복구할수 없습니다.", "spacing_typo"),
])
def test_detect_mechanical_layer3_rules(text, expected_kind):
    kinds = {m.kind for m in detect_awkward(text, ComponentType.GENERAL)}
    assert expected_kind in kinds


@pytest.mark.parametrize("text", [
    "설정을 저장했습니다.",
    "삭제하시겠습니까?",
    "청소 중",
    "로딩 중...",
    "{{provider}}(으)로 로그인",
    "1) 첫 번째 항목 2) 두 번째 항목",
    "비밀번호를 변경합니다.",
    "삭제한 문서는 되돌릴 수 없습니다.",
    "액세스 권한이 필요합니다.",
    "정상 값이에요.",
    "서버가 작동하면 표시할 거예요.",
    "클릭 시 삭제됩니다.",
    "복구할 수 없습니다.",
    "임시 저장",
    "즉시 적용",
])
def test_detect_mechanical_layer3_ignores_clean_copy(text):
    assert detect_awkward(text, ComponentType.GENERAL) == []


def test_team_punctuation_is_not_an_ai_tell():
    """낫표·가운뎃점·줄표를 팀이 일부러 쓰는 저장소(emma: 「」 64개, · 201개)에서는 'AI체 문장부호' 규칙을 끈다."""
    from koux.naturalness import detect_awkward
    from koux.profile import punctuation_habits
    from koux.projectcfg import ProjectConfig, project_overrides

    text = "다른 거래처로 옮기려면 「복사하여 등록」을 사용하세요."
    assert any(m.kind == "ai_punctuation" for m in detect_awkward(text))
    assert not any(m.kind == "ai_punctuation" for m in detect_awkward(text, keep_punct=["「」"]))
    assert not detect_awkward("도면 · 시방서 · 계산서 PDF를 분석합니다.", keep_punct=["·"])
    texts = [f"「화면 {i}」을 여세요." for i in range(12)] + ["가 · 나 · 다"] * 3 + ["저장했습니다."] * 50
    assert punctuation_habits(texts) == {"「」": 12}  # 10개 이상 쓰는 부호만
    over = project_overrides(ProjectConfig(root=".", auto={"strings": 100, "quality": 0.9, "punct": {"「」": 12}}))
    assert over["project"]["keep_punct"] == ["「」"]
