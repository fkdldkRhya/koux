"""편집된 소스에서 한글 UI 문자열을 찾는다 (훅 경로)."""

import json
import re
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path
from typing import Literal

from koux.projectcfg import ProjectConfig

HANGUL = re.compile(r"[가-힣]")
CODE_SUFFIXES = {".tsx", ".jsx", ".ts", ".js", ".mjs", ".cjs", ".vue", ".svelte"}
SKIP_DIRS = {"node_modules", "dist", "build", ".next", ".nuxt", ".git", "out", "coverage", ".svelte-kit"}
_KO_LOCALE = re.compile(r"^ko([-_][A-Za-z]{2})?$")
_JSX_STOP = set("\"'`;=()")
Kind = Literal["jsx_text", "string", "template", "json_value"]


@dataclass
class Found:
    text: str
    line: int
    context: str
    kind: Kind


def _rel(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except (ValueError, OSError):
        return path.as_posix()


def _glob(rel: str, pattern: str) -> bool:
    return fnmatch(rel, pattern) or (pattern.startswith("**/") and fnmatch(rel, pattern[3:]))


def _rel_parts(path: Path, root: Path | None) -> tuple[str, ...]:
    """프로젝트 루트 기준 디렉터리 부분. 루트 밖이면 파일명만 본다 (상위 경로 이름에 속지 않게)."""
    if not Path(path).is_absolute():
        return Path(path).parts[:-1]
    if root is not None:
        try:
            return Path(path).resolve().relative_to(Path(root).resolve()).parts[:-1]
        except (ValueError, OSError):
            pass
    return ()


def _is_ko_json(path: Path, root: Path | None) -> bool:
    if path.suffix != ".json":
        return False
    if _KO_LOCALE.match(path.stem) or path.name.endswith((".ko.json", ".ko-KR.json")):
        return True
    return any(_KO_LOCALE.match(p) for p in _rel_parts(path, root))


def is_target(path: Path, cfg: ProjectConfig) -> bool:
    path = Path(path)
    if any(p in SKIP_DIRS for p in _rel_parts(path, cfg.root)):
        return False
    rel = _rel(path, cfg.root)
    if any(_glob(rel, pat) for pat in cfg.exclude):
        return False
    if any(_glob(rel, pat) for pat in cfg.include):
        return True
    return path.suffix in CODE_SUFFIXES or _is_ko_json(path, cfg.root)


def is_test_file(path: Path, root: Path | None = None) -> bool:
    path = Path(path)
    name = path.name
    if re.search(r"\.(test|spec|stories|story)\.[^.]+$", name):
        return True
    return any(p in ("__tests__", "__mocks__", "tests", "test", "e2e", "cypress", "playwright") for p in _rel_parts(path, root))


# ── 스캐너 ─────────────────────────────────────────────────────────


def _scan_code(src: str) -> list[tuple[str, int, Kind]]:
    """(텍스트, 시작 오프셋, 종류). 주석은 건너뛰고 문자열·템플릿·JSX/HTML 텍스트를 모은다."""
    out: list[tuple[str, int, Kind]] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        two = src[i : i + 2]
        if two == "//" and (i == 0 or src[i - 1] in " \t\n;{}(),"):
            j = src.find("\n", i)
            i = n if j < 0 else j
            continue
        if two == "/*":
            j = src.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        if src.startswith("<!--", i):
            j = src.find("-->", i + 4)
            i = n if j < 0 else j + 3
            continue
        if c in "\"'":
            j = i + 1
            while j < n and src[j] != c and src[j] != "\n":
                j += 2 if src[j] == "\\" else 1
            out.append((src[i + 1 : j], i + 1, "string"))
            i = j + 1
            continue
        if c == "`":
            j, depth = i + 1, 0
            while j < n:
                if src[j] == "\\":
                    j += 2
                    continue
                if src.startswith("${", j):
                    depth += 1
                    j += 2
                    continue
                if src[j] == "}" and depth:
                    depth -= 1
                elif src[j] == "`" and not depth:
                    break
                j += 1
            out.append((src[i + 1 : j], i + 1, "template"))
            i = j + 1
            continue
        if c == ">":
            j = i + 1
            while j < n and src[j] not in "<{}":
                j += 1
            seg = src[i + 1 : j]
            if HANGUL.search(seg) and not (_JSX_STOP & set(seg)) and "//" not in seg:
                lead = len(seg) - len(seg.lstrip())
                out.append((" ".join(seg.split()), i + 1 + lead, "jsx_text"))
                i = j
                continue
        i += 1
    return out


def _scan_json(src: str) -> list[tuple[str, int, Kind]] | None:
    try:
        data = json.loads(src)
    except ValueError:
        return None
    out: list[tuple[str, int, Kind]] = []
    cursor = 0

    def walk(v) -> None:
        nonlocal cursor
        if isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
        elif isinstance(v, str):
            enc = json.dumps(v, ensure_ascii=False)
            pos = src.find(enc, cursor)
            if pos < 0:
                pos = src.find(enc)
            if pos >= 0:
                cursor = pos + len(enc)
            out.append((v, max(pos, 0) + 1, "json_value"))

    walk(data)
    return out


def _line_of(src: str, offset: int) -> int:
    return src.count("\n", 0, offset) + 1


def _skip(lines: list[str], line: int, text: str) -> bool:
    cur = lines[line - 1] if 0 < line <= len(lines) else ""
    prev = lines[line - 2] if line >= 2 else ""
    if "koux-ignore" in cur or "koux-ignore" in prev:
        return True
    head = cur.split(text, 1)[0] if text and text in cur else cur
    if re.search(r"console\.\w+\s*\(", head):
        return True
    return bool(re.match(r"\s*(import\b|export\s.+\sfrom\b)", cur)) or "require(" in head


def _extract(path: Path, src: str) -> list[tuple[str, int, Kind]]:
    if Path(path).suffix == ".json":
        got = _scan_json(src)
        if got is not None:
            return got
    return _scan_code(src)


def extract_strings(path: Path, full_text: str, changed_text: str | None = None) -> list[Found]:
    lo, hi, src = 0, len(full_text), full_text
    snippet_only = False
    if changed_text is not None:
        pos = full_text.find(changed_text)
        if pos >= 0:
            lo, hi = pos, pos + len(changed_text)
        else:
            src, lo, hi, snippet_only = changed_text, 0, len(changed_text), True
    lines = src.splitlines()
    seen: set[tuple[str, int]] = set()
    out: list[Found] = []
    for text, off, kind in _extract(path, src):
        if not (lo <= off < hi) or not HANGUL.search(text):
            continue
        line = _line_of(src, off)
        if _skip(lines, line, text):
            continue
        shown_line = 0 if snippet_only else line
        if (text, shown_line) in seen:
            continue
        seen.add((text, shown_line))
        ctx = "\n".join(lines[max(0, line - 6) : line + 5])
        out.append(Found(text=text, line=shown_line, context=ctx, kind=kind))
    return out


def count_open(path: Path, original: str) -> int:
    """파일에 아직 남아 있는(koux-ignore 아닌) 문구 중 원문과 정확히 같은 것의 개수."""
    try:
        full = Path(path).read_text(encoding="utf-8")
    except OSError:
        return 0
    return sum(1 for f in extract_strings(Path(path), full) if f.text == original)
