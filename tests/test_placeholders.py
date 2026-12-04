from koux.placeholders import placeholder_multiset, protect, restore


def test_roundtrip():
    m, t = protect("{name}님, <b>{{count}}</b>개 남았어요 %s")
    assert "⟦" in m and "{" not in m and "<b>" not in m
    assert restore(m, t) == "{name}님, <b>{{count}}</b>개 남았어요 %s"


def test_reordered_placeholders_ok():
    m, t = protect("{a}가 {b}를")
    swapped = "⟦1⟧를 ⟦0⟧가"
    assert placeholder_multiset(swapped) == placeholder_multiset(m)
    assert restore(swapped, t) == "{b}를 {a}가"


def test_missing_placeholder_detected():
    m, _ = protect("{name}님 환영해요")
    assert placeholder_multiset("환영해요") != placeholder_multiset(m)


def test_template_literal_and_i18next_tags():
    m, t = protect("${user.name}님 <1>확인</1>")
    assert m.count("⟦") == 2  # 짧은 짝 태그는 안쪽까지 하나
    assert restore(m, t) == "${user.name}님 <1>확인</1>"


def test_printf_variants():
    m, t = protect("%(count)d개 · %1$s · %@")
    assert m.count("⟦") == 3 and restore(m, t) == "%(count)d개 · %1$s · %@"


def test_no_placeholders():
    assert protect("저장") == ("저장", [])


def test_protects_optional_chaining_and_index_expressions():
    from koux.placeholders import protect

    assert protect("{user?.name}님 안녕하세요")[1] == ["{user?.name}"]
    assert protect("{items[0].title} 외 {count - 1}건")[1] == ["{items[0].title}", "{count - 1}"]


def test_adjacent_tokens_become_one_placeholder():  # ⟦0⟧⟦1⟧⟦2⟧처럼 붙어 있으면 모델이 하나를 빠뜨린다
    masked, tokens = protect("<b>{name}</b>님이 초대되었습니다")
    assert (masked, tokens) == ("⟦0⟧님이 초대되었습니다", ["<b>{name}</b>"])
    assert restore("⟦0⟧님을 초대했어요", tokens) == "<b>{name}</b>님을 초대했어요"


def test_tokens_separated_by_text_stay_apart():
    assert protect("{a} 그리고 {b}")[1] == ["{a}", "{b}"]


def test_short_paired_tag_masks_its_content():  # 안쪽 글자를 따로 두면 모델이 태그를 깨뜨린다
    assert protect("파일 <b>3개</b>를 올렸어요") == ("파일 ⟦0⟧를 올렸어요", ["<b>3개</b>"])
    assert protect("<1>약관</1>에 동의해요") == ("⟦0⟧에 동의해요", ["<1>약관</1>"])


def test_long_or_nested_tag_content_stays_editable():
    assert protect("<p>이 문장은 서른 글자를 훌쩍 넘겨서 모델이 다듬을 수 있어야 하는 긴 본문입니다</p>")[1] == ["<p>", "</p>"]


def test_paired_tag_never_hides_the_whole_copy():  # 문구 전체가 태그 안이면 안쪽 글자를 모델에게 보여 준다
    masked, tokens = protect("<b>당신의 계정이 삭제되었습니다</b>")
    assert masked == "⟦0⟧당신의 계정이 삭제되었습니다⟦1⟧" and tokens == ["<b>", "</b>"]
