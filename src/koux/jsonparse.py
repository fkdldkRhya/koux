"""sLM 출력에서 JSON 블록만 안정적으로 꺼낸다."""

import json
import re

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json(text: str) -> dict | list:
    text = text.strip()
    try:
        return json.loads(text)
    except ValueError:
        pass
    for m in _FENCE_RE.finditer(text):
        try:
            return json.loads(m.group(1).strip())
        except ValueError:
            continue

    decoder = json.JSONDecoder()
    first = None
    for i, ch in enumerate(text):
        if ch not in "{[":
            continue
        try:
            obj, _ = decoder.raw_decode(text, i)
        except ValueError:
            continue
        if isinstance(obj, dict) and "items" in obj:
            return obj
        if first is None and isinstance(obj, (dict, list)):
            first = obj
    if first is not None:
        return first
    raise ValueError("JSON을 찾지 못했습니다")
