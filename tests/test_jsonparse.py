import pytest

from koux.jsonparse import extract_json


@pytest.mark.parametrize(
    "raw",
    [
        '{"items": []}',
        '```json\n{"items": []}\n```',
        '네, 결과입니다:\n{"items": []}\n감사합니다',
        '<think>음..{x}</think>{"items": []}',
        '{"note": 1} 그리고 {"items": []}',
    ],
)
def test_extracts(raw):
    assert extract_json(raw) == {"items": []}


def test_braces_inside_strings():
    assert extract_json('{"a": "괄호 } 포함"}') == {"a": "괄호 } 포함"}


def test_garbage_raises():
    with pytest.raises(ValueError):
        extract_json("죄송합니다")
