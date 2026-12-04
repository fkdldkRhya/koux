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
    assert m.count("⟦") == 3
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
