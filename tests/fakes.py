import json
from collections.abc import Callable

from koux.adapters.base import ModelAdapter


class FakeAdapter(ModelAdapter):
    """응답 리스트(순서대로) 또는 messages→응답 함수."""

    name = "fake:test"

    def __init__(self, responses: list | Callable[[list[dict]], str]):
        self.responses = responses
        self.calls: list[list[dict]] = []

    async def generate(self, messages, *, temperature, max_tokens, json_mode=False):
        self.calls.append(messages)
        if callable(self.responses):
            r = self.responses(messages)
        else:
            r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    async def health(self):
        return True, "연결됨"


def request_items(messages: list[dict]) -> list[dict]:
    content = messages[-1]["content"]
    return json.loads(content.split("<items>")[1].split("</items>")[0])


def echo_unchanged(messages):
    return json.dumps(
        {"items": [{"id": i["id"], "component_type": i["component_type"], "changed": False, "polished": i["text"], "reason": ""} for i in request_items(messages)]},
        ensure_ascii=False,
    )


def replacer(mapping: dict[str, tuple[str, str]]):
    """원문(마스킹 기준) → (수정문, 이유). 나머지는 그대로."""

    def fn(messages):
        out = []
        for i in request_items(messages):
            if i["text"] in mapping:
                new, why = mapping[i["text"]]
                out.append({"id": i["id"], "component_type": i["component_type"] if i["component_type"] != "auto" else "button", "changed": True, "polished": new, "reason": why})
            else:
                out.append({"id": i["id"], "component_type": i["component_type"], "changed": False, "polished": i["text"], "reason": ""})
        return json.dumps({"items": out}, ensure_ascii=False)

    return fn
