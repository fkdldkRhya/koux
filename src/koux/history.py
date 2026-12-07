"""커밋 기록에서 팀이 반복해 바꿔 온 표현을 배운다.

화면 문구 파일의 diff에서 한국어 문자열 전/후 쌍을 뽑고, 낱말 하나만 바뀐 교체를 센다.
3번 이상 나왔고 반대 방향이 드문 교체만 규칙으로 쓴다
(실제 저장소 측정: 3회 기준 양성 150개 중 11개 적중, 안 바뀐 문구 100개 중 오탐 0. 2회 기준은 오탐 2).
"""

import difflib
import re
import subprocess
from collections import Counter
from functools import lru_cache
from pathlib import Path

from koux.hooks.extract import is_target, is_test_file
from koux.projectcfg import ProjectConfig

MIN_USES = 3
MAX_RULES = 40
_STR = re.compile(r"""["'`]([^"'`\n]*[가-힣][^"'`\n]*)["'`]""")
_PUN = ".,?!…·:;"
_HANGUL = re.compile(r"[가-힣]")
_WORD = re.compile(r"[^\s]+")


def _core(token: str) -> str:
    return token.strip(_PUN)


def _word_swaps(before: str, after: str) -> set[tuple[str, str]]:
    a, b = [_core(t) for t in before.split()], [_core(t) for t in after.split()]
    return {(a[i1], b[j1]) for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b).get_opcodes()
            if op == "replace" and i2 - i1 == 1 and j2 - j1 == 1 and a[i1] and b[j1]}


def edit_pairs(root: Path, cfg: ProjectConfig, rev: str = "HEAD") -> list[tuple[str, str]]:
    """rev까지의 기록에서 (고치기 전, 고친 후) 문구 쌍. git이 없거나 실패하면 빈 목록."""
    root = Path(root)
    try:
        log = subprocess.run(
            ["git", "log", "-p", "-U0", "--no-merges", "--format=@@C %h", rev, "--", "*.ts", "*.tsx", "*.js", "*.jsx", "*.vue", "*.svelte",
             ":!**/generated/**", ":!**/*.d.ts"], cwd=root, capture_output=True, text=True, check=True, timeout=120).stdout
    except (OSError, subprocess.SubprocessError):
        return []

    @lru_cache(maxsize=None)
    def ok(rel: str) -> bool:
        p = root / rel
        return is_target(p, cfg) and not is_test_file(p, cfg.root)

    out: list[tuple[str, str]] = []
    path: str | None = None
    minus: list[str] = []
    plus: list[str] = []

    def flush() -> None:
        for a in minus:
            b = max(plus, key=lambda x: difflib.SequenceMatcher(None, a, x).ratio(), default=None)
            if b and a != b and difflib.SequenceMatcher(None, a, b).ratio() >= 0.5:
                out.append((a, b))
        minus.clear()
        plus.clear()

    for line in log.splitlines():
        if line.startswith("+++ "):
            flush()
            path = line[6:] if line.startswith("+++ b/") else None
        elif line.startswith("@@"):
            flush()
        elif path is None or not ok(path):
            continue
        elif line.startswith("-") and not line.startswith("---"):
            minus.extend(_STR.findall(line))
        elif line.startswith("+"):
            plus.extend(_STR.findall(line))
    flush()
    return list(dict.fromkeys(out))


def replacements(root: Path, cfg: ProjectConfig, rev: str = "HEAD", current: list[str] | None = None) -> dict[str, str]:
    """{팀이 버린 낱말: 대신 쓰는 낱말}. 많이 나온 순.

    current(지금 저장소의 문구)를 주면, 바꾼 횟수보다 더 많이 남아 있는 낱말은 뺀다:
    팀이 버린 낱말이 아니라 특정 화면의 이름을 바꾼 것이다(예: 어느 표의 '적층' → '사양')."""
    remain: Counter[str] = Counter(_core(t) for s in current or [] for t in s.split())
    count: Counter[tuple[str, str]] = Counter()
    for before, after in edit_pairs(root, cfg, rev):
        count.update(_word_swaps(before, after))
    rules: dict[str, str] = {}
    for (u, v), n in count.most_common():
        if n < MIN_USES:
            break
        if u.startswith(v) or v.startswith(u):
            continue  # 조사만 붙이거나 뗀 것: 낱말 교체가 아니다
        if len(_HANGUL.findall(u)) >= 2 and count[(v, u)] * 3 < n and remain[u] <= n and u not in rules:
            rules[u] = v
    return dict(list(rules.items())[:MAX_RULES])


PUNCT_MARKS = ("「", "·", "—")
MIN_PUNCT_DROPS = 5


def punct_dropped(root: Path, cfg: ProjectConfig, rev: str = "HEAD") -> list[str]:
    """팀이 지워 가는 문장부호: 고친 기록에서 5번 이상 지웠고, 지운 횟수가 넣은 횟수의 두 배 이상."""
    pairs = edit_pairs(root, cfg, rev)
    out = []
    for m in PUNCT_MARKS:
        gone, came = sum(m in a and m not in b for a, b in pairs), sum(m not in a and m in b for a, b in pairs)
        if gone >= MIN_PUNCT_DROPS and gone >= 2 * came:
            out.append("「」" if m == "「" else m)
    return out


def apply_replacements(text: str, rules: dict[str, str]) -> str:
    """낱말 전체가 규칙과 같을 때만 바꾼다(앞뒤 문장부호는 그대로): '줄이' 규칙이 '줄이세요'를 건드리지 않게."""
    if not rules:
        return text

    def swap(m: re.Match) -> str:
        token = m.group()
        core = _core(token)
        if core not in rules:
            return token
        start = token.index(core)
        return token[:start] + rules[core] + token[start + len(core):]

    return _WORD.sub(swap, text)


MAX_EXAMPLES = 12
_CODEISH = re.compile(r"[a-z]{4,}|[{}$=<>]")


def edit_examples(root: Path, cfg: ProjectConfig, rev: str = "HEAD") -> list[list[str]]:
    """팀이 실제로 고친 짧은 예: 자주 나온 낱말 교체 유형마다 가장 짧은 쌍 하나. 리라이터가 팀의 방향을 일반화하는 데 쓴다."""
    by: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for before, after in edit_pairs(root, cfg, rev):
        if len(before) > 50 or _CODEISH.search(before):
            continue
        for swap in _word_swaps(before, after):
            by.setdefault(swap, []).append((before, after))
    out: list[list[str]] = []
    seen: set[str] = set()
    for _, pairs in sorted(by.items(), key=lambda kv: -len(kv[1])):
        a, b = min(pairs, key=lambda p: len(p[0]))
        if a not in seen:
            seen.add(a)
            out.append([a, b])
        if len(out) == MAX_EXAMPLES:
            break
    return out
