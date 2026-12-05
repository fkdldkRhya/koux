from koux.glossary import load_glossary, merge_glossary
from koux.types import ComponentType


def test_default_has_all_components_and_tones():
    g = load_glossary()
    assert set(g.components) == {c.value for c in ComponentType if c not in (ComponentType.AUTO, ComponentType.API_DOC)}
    assert g.api_doc is not None and len(g.api_doc.good) >= 3 and len(g.api_doc.bad) >= 3
    assert set(g.tones) == {"friendly", "b2b", "formal"}
    assert len(g.examples) >= 15
    assert all(len(c.good) >= 3 and len(c.bad) >= 3 for c in g.components.values())


def test_merge_deep_and_append_examples():
    g = load_glossary()
    n = len(g.examples)
    m = merge_glossary(g, {"tones": {"friendly": {"description": "X"}}, "examples": [{"bad": "a", "good": "b", "reason": "r"}]})
    assert m.tones["friendly"].description == "X"
    assert m.tones["friendly"].examples == g.tones["friendly"].examples
    assert len(m.examples) == n + 1
    assert g.tones["friendly"].description != "X"  # 원본 불변


def test_load_with_path_merges(tmp_path):
    p = tmp_path / "g.yaml"
    p.write_text("components:\n  button:\n    description: 팀 버튼 규칙\n", encoding="utf-8")
    g = load_glossary(p)
    assert g.components["button"].description == "팀 버튼 규칙"
    assert g.components["button"].good  # 기본값 유지
