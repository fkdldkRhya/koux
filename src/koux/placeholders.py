"""i18n 변수·인라인 태그를 ⟦n⟧ 자리표시자로 보호하고 되돌린다."""

import re
from collections import Counter

# 문자열·태그·중첩 괄호가 없는 단순 식. JSX 텍스트 속 {식}과 i18n {변수}를 함께 덮는다
JSX_EXPR = r"\{(?!/\*)[\w.$?!\[\]()+\-*/%,: ]+\}"

_PATTERNS = [
    r"<([A-Za-z][\w-]*)(?:\s[^<>]*)?>[^<>]{1,20}</\1>",  # <b>3개</b>: 짧은 강조는 안쪽까지 통째로
    r"<(\d+)>[^<>]{1,20}</\2>",  # i18next <1>약관</1>
    r"\{\{\s*[^{}]+?\s*\}\}",  # {{count}}
    r"\$\{[^}]+\}",  # ${user.name}
    JSX_EXPR,  # {name}, {user?.name}, {items[0].title}, {count - 1}
    r"%\(\w+\)[sdif]",  # %(name)s
    r"%\d+\$[sdif@]",  # %1$s
    r"%[sdif@]",  # %s
    r"</?[A-Za-z][\w-]*(?:\s[^<>]*)?/?>",  # <b>, </b>, <br/>
    r"</?\d+>",  # i18next <1></1>
]
_ONE = "|".join(f"(?:{p})" for p in _PATTERNS)
_TOKEN_RE = re.compile(f"(?:{_ONE})+")  # 맞붙은 토큰(<b>{name}</b>)은 자리표시자 하나로
_BASIC_RE = re.compile("(?:" + "|".join(f"(?:{p})" for p in _PATTERNS[2:]) + ")+")  # 짝 태그 통째 마스킹 없이
_HANGUL = re.compile(r"[가-힣]")
_MARK_RE = re.compile(r"⟦(\d+)⟧")


def protect(text: str) -> tuple[str, list[str]]:
    tokens: list[str] = []

    def sub(m: re.Match) -> str:
        tokens.append(m.group(0))
        return f"⟦{len(tokens) - 1}⟧"

    masked = _TOKEN_RE.sub(sub, text)
    if _HANGUL.search(text) and not _HANGUL.search(_MARK_RE.sub("", masked)):  # 문구 전체를 숨기면 검수할 게 없다
        tokens.clear()
        masked = _BASIC_RE.sub(sub, text)
    return masked, tokens


def restore(masked: str, tokens: list[str]) -> str:
    def sub(m: re.Match) -> str:
        i = int(m.group(1))
        return tokens[i] if i < len(tokens) else m.group(0)

    return _MARK_RE.sub(sub, masked)


def placeholder_multiset(masked: str) -> Counter[str]:
    return Counter(_MARK_RE.findall(masked))
