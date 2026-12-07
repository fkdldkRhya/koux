"""편집된 소스에서 한글 UI 문자열을 찾는다 (훅 경로)."""

import json
import re
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path
from typing import Literal

from koux.placeholders import JSX_EXPR
from koux.projectcfg import ProjectConfig

HANGUL = re.compile(r"[가-힣]")
CODE_SUFFIXES = {".tsx", ".jsx", ".ts", ".js", ".mjs", ".cjs", ".vue", ".svelte"}
SKIP_DIRS = {"node_modules", "dist", "build", ".next", ".nuxt", ".git", "out", "coverage", ".svelte-kit"}
_KO_LOCALE = re.compile(r"^ko([-_][A-Za-z]{2})?$")
_TAG_HEAD = re.compile(r"<(?:/?[A-Za-z][\w.:-]*(?:\s.*)?/?)?>$", re.S)
_CMP_BEFORE = re.compile(r"(?:[=!]==?|\bcase)\s*$")
_CMP_AFTER = re.compile(r"\s*[=!]==?")
_UNION_BEFORE = re.compile(r"(?<!\|)\|\s*$")  # 타입 유니온 "a" | "b" (|| 는 제외)
_UNION_AFTER = re.compile(r"\s*\|(?!\|)")
_EXPR_RE = re.compile(JSX_EXPR)
_QUOTED = re.compile(r"\"[^\"\n]*\"|'[^'\n]*'|`[^`]*`")
_NO_JSX = {".ts", ".mts", ".cts"}  # TypeScript는 .ts에 JSX를 허용하지 않는다: 여기서 '>' 뒤 글자는 타입·주석이다
_GENERATED_NAME = re.compile(r"\.(gen|generated)\.[^.]+$")
_TYPE_DEF_NAME = re.compile(r"\.d\.[cm]?ts$", re.I)
_API_DOC_NAME = re.compile(r"(?:^|[-_.])(?:openapi|swagger)(?:[-_.][^.]*)?\.(?:json|ya?ml|[cm]?[jt]s)$", re.I)
_GENERATED_HEAD = re.compile(r"auto-?generated|@generated|do not (edit|make direct changes)", re.I)
_OPENAPI_JSON_HEAD = re.compile(r'"(?:openapi|swagger)"\s*:\s*"', re.I)
_API_DECORATOR = re.compile(r"@Api[A-Z]\w*\s*\(")
_LINE_COMMENT_BEFORE = re.compile(r"(?:^|[ \t;{}(),])//")
_JSX_PROP_BEFORE = re.compile(r"([A-Za-z][\w-]*)\s*=\s*(?:\{\s*)?$")
_OBJ_KEY_BEFORE = re.compile(r"""(?:^|[{,\n])\s*["']?([A-Za-z_][\w.-]{1,40})["']?\s*:\s*$""")
_HELPER_ARG_BEFORE = re.compile(r"""\b(?:q|param|query|field|prop|col|column|op)\s*\(\s*["']([A-Za-z_][\w.-]{1,40})["']\s*,[^)\n]{0,80}$""")
_JSX_OPEN_TAG = re.compile(r"<([A-Za-z][\w.:-]*)(?:\s[^<>]*)?>$", re.S)
_GENERIC_KEYS = frozenset({"description", "summary", "text", "message", "title", "label", "placeholder", "content", "body"})
Kind = Literal["jsx_text", "string", "template", "json_value"]


_INTERNAL_TOOL_DIRS = frozenset({"migrator", "migrations", "transform", "scripts", "tools", "cli", "seeds", "seed"})
_SURFACE_LABEL = {"web_ui": "화면 UI", "internal_tool": "내부 도구·이관 로그", "api_doc": "API 문서"}
_HEADING_RE = re.compile(r"<h[1-4][^>]*>([^<]{2,40})</h[1-4]>")
_LABEL_MAP_RE = re.compile(r"\b([A-Z][A-Z0-9_]{2,20})\s*(?::\s*Record<[^>]+>)?\s*=\s*\{([^}]{4,300})\}")


@dataclass
class Found:
    text: str
    line: int
    context: str
    kind: Kind
    identifier: str | None = None
    component_type: str = "auto"
    surface: str = "web_ui"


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


def is_api_doc_file(path: Path) -> bool:
    """OpenAPI/Swagger 정의 파일인지 (예: openapi.json, models-openapi.ts, foo-swagger-v2.ts)."""
    return bool(_API_DOC_NAME.search(Path(path).name))


def is_explicitly_included(path: Path, cfg: ProjectConfig) -> bool:
    """프로젝트 설정의 include 패턴에 명시적으로 매치되는지."""
    if not cfg.include:
        return False
    rel = _rel(Path(path), cfg.root)
    return any(_glob(rel, pat) for pat in cfg.include)


def is_target(path: Path, cfg: ProjectConfig) -> bool:
    path = Path(path)
    parts = _rel_parts(path, cfg.root)
    if any(p in SKIP_DIRS or p in ("generated", "__generated__") for p in parts) or _GENERATED_NAME.search(path.name):
        return False  # 생성된 코드·빌드 산출물은 제외
    rel = _rel(path, cfg.root)
    if any(_glob(rel, pat) for pat in cfg.exclude):
        return False
    if any(_glob(rel, pat) for pat in cfg.include):
        return True
    if _TYPE_DEF_NAME.search(path.name) or is_api_doc_file(path):
        return False  # 타입 선언(.d.ts)·OpenAPI/Swagger 문서는 기본 화면 문구 검수에서 제외 (include로 opt-in 가능)
    return path.suffix in CODE_SUFFIXES or _is_ko_json(path, cfg.root)


def is_test_file(path: Path, root: Path | None = None) -> bool:
    path = Path(path)
    name = path.name
    if re.search(r"\.(test|spec|stories|story)\.[^.]+$", name):
        return True
    return any(p in ("__tests__", "__mocks__", "tests", "test", "e2e", "cypress", "playwright") for p in _rel_parts(path, root))


# ── 스캐너 ─────────────────────────────────────────────────────────


def _open_tag_reaches(src: str, k: int, i: int) -> bool:
    """k의 '<'로 시작한 태그가 i의 '>'까지 이어지는지: 중괄호 밖에서 먼저 닫히지 않아야 한다."""
    depth, j = 0, k + 1
    while j < i:
        c = src[j]
        if c in "\"'`":
            end = src.find(c, j + 1)
            if end < 0 or end >= i:
                return False
            j = end + 1
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth < 0:
                return False
        elif c == ">" and depth == 0 and src[j - 1] != "=":
            return False
        j += 1
    return depth == 0


def _closes_tag(src: str, i: int) -> bool:
    """i의 '>'가 JSX/HTML 태그를 닫는지. 화살표(=>), 비교(a > b), 제네릭(useState<T>)은 아니다."""
    if i and src[i - 1] in "=-":
        return False
    k = src.rfind("<", 0, i)
    for _ in range(8):  # 속성 안의 '<'(a < b)는 건너뛰고 더 앞의 태그 시작을 찾는다
        if k < 0 or i - k > 2000:
            return False
        if not (k and (src[k - 1].isalnum() or src[k - 1] in "_$")) and _TAG_HEAD.fullmatch(src, k, i + 1) and _open_tag_reaches(src, k, i):
            return True
        k = src.rfind("<", 0, k)
    return False


def _jsx_segment(src: str, start: int) -> int:
    """JSX 텍스트의 끝 위치. 단순 {식}은 문구의 일부로 포함하고, 복잡한 식이나 태그에서 멈춘다."""
    j, n = start, len(src)
    while j < n:
        c = src[j]
        if c == "{":
            m = _EXPR_RE.match(src, j)
            if not m:
                break
            j = m.end()
            continue
        if c in "<}":
            break
        j += 1
    return j


def _is_comparison(src: str, off: int, raw: str) -> bool:
    """UI 문구가 아닌 값 리터럴: 비교·분기(status === "완료", case "환불":)와 타입 유니온("입력" | "확인")."""
    before, after = max(off - 1, 0), off + len(raw) + 1
    return bool(
        _CMP_BEFORE.search(src, 0, before) or _CMP_AFTER.match(src, after)
        or _UNION_BEFORE.search(src, 0, before) or _UNION_AFTER.match(src, after)
    )


def _text_follows(src: str, i: int) -> bool:
    """'}' 뒤가 JSX 텍스트인지: 따옴표 밖에 한글이 있으면 코드가 아니라 화면 문구다."""
    seg = src[i + 1 : _jsx_segment(src, i + 1)]
    if ">" in seg:  # {del}>문구 처럼 아직 태그 속성 안
        return False
    return bool(HANGUL.search(_QUOTED.sub("", seg)))


def _scan_code(src: str, jsx: bool = True) -> list[tuple[str, int, Kind]]:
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
        if jsx and ((c == ">" and _closes_tag(src, i)) or (c == "}" and _text_follows(src, i))):
            j = _jsx_segment(src, i + 1)
            seg = src[i + 1 : j]
            if HANGUL.search(seg) and not any(m in seg for m in ("//", "/*", "*/")):
                lead = len(seg) - len(seg.lstrip())
                out.append((" ".join(seg.split()), i + 1 + lead, "jsx_text"))
                i = j
                continue
        i += 1
    return out


def _api_decorator_spans(src: str) -> list[tuple[int, int]]:
    """@ApiOperation(...), @ApiProperty(...) 같은 OpenAPI/Swagger 데코레이터 호출 범위를 찾는다."""
    spans: list[tuple[int, int]] = []
    n = len(src)
    for m in _API_DECORATOR.finditer(src):
        # 주석 줄 안에 있는 @Api...는 무시 (URL의 http://는 주석이 아니다)
        ls = src.rfind("\n", 0, m.start()) + 1
        if _LINE_COMMENT_BEFORE.search(src[ls : m.start()]):
            continue
        i = m.end()
        depth = 1
        while i < n and depth > 0:
            c = src[i]
            two = src[i : i + 2]
            if two == "//":
                j = src.find("\n", i)
                i = n if j < 0 else j + 1
                continue
            if two == "/*":
                j = src.find("*/", i + 2)
                i = n if j < 0 else j + 2
                continue
            if c in "\"'":
                i += 1
                while i < n and src[i] != c and src[i] != "\n":
                    i += 2 if src[i] == "\\" else 1
                i += 1
                continue
            if c == "`":
                i += 1
                tdepth = 0
                while i < n:
                    if src[i] == "\\":
                        i += 2
                        continue
                    if src.startswith("${", i):
                        tdepth += 1
                        i += 2
                        continue
                    if src[i] == "}" and tdepth:
                        tdepth -= 1
                    elif src[i] == "`" and not tdepth:
                        i += 1
                        break
                    i += 1
                continue
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            i += 1
        spans.append((m.start(), i))
    return spans


_API_STRUCT_KEYS = frozenset({
    "properties", "schema", "items", "responses", "response", "content", "headers",
    "example", "examples", "components", "schemas", "parameters", "requestbody",
    "default", "data", "body", "params", "query", "shape", "fields", "meta",
    "paths", "info", "servers", "tags", "security", "links", "callbacks",
    "allof", "anyof", "oneof", "not", "additionalproperties", "patternproperties",
})
_STD_TYPES = {
    "boolean": "boolean", "number": "number", "integer": "number",
    "string": "string", "array": "array", "enum": "enum", "date": "date",
}
_DESCRIBE_BEFORE = re.compile(r"\.describe\s*\(\s*$")
_SHALLOW_TYPE = re.compile(r"""(?:^|[{,\s])["']?type["']?\s*:\s*["'](boolean|number|integer|string|array)["']""")


def _skip_string_back(src: str, pos: int) -> int:
    """pos가 닫는 따옴표일 때 대응하는 여는 따옴표 직전으로 건너뛴다."""
    q = src[pos]
    i = pos - 1
    while i >= 0:
        if src[i] == q:
            bs = 0
            k = i - 1
            while k >= 0 and src[k] == "\\":
                bs += 1
                k -= 1
            if bs % 2 == 0:
                return i - 1
        i -= 1
    return -1


def _skip_balanced_back(src: str, pos: int, limit: int = 2000) -> int:
    """pos의 닫는 괄호 (), {}, []에 대응하는 여는 괄호 인덱스를 찾는다."""
    close_ch = src[pos]
    open_ch = {")": "(", "}": "{", "]": "["}[close_ch]
    depth = 1
    i = pos - 1
    floor = max(0, pos - limit)
    while i >= floor:
        c = src[i]
        if c in "\"'`":
            i = _skip_string_back(src, i)
            continue
        if c == close_ch:
            depth += 1
        elif c == open_ch:
            depth -= 1
            if depth == 0:
                return i
        i -= 1
    return -1


def _find_enclosing_brace(src: str, pos: int, limit: int = 1200) -> int:
    """pos를 감싸는 가장 가까운 여는 '{'의 인덱스를 찾는다."""
    depth = 0
    i = pos - 1
    floor = max(0, pos - limit)
    while i >= floor:
        c = src[i]
        if c in "\"'`":
            i = _skip_string_back(src, i)
            continue
        if c in ")]":
            i = _skip_balanced_back(src, i, limit) - 1
            continue
        if c == "}":
            depth += 1
        elif c == "{":
            if depth == 0:
                return i
            depth -= 1
        i -= 1
    return -1


def _strip_nested_groups(s: str) -> str:
    """객체 본문 앞조각에서 중첩 (), {}, [] 안을 제거해 최상위 속성만 남긴다."""
    out: list[str] = []
    depth = 0
    for c in s:
        if c in "({[":
            depth += 1
        elif c in ")}]":
            depth = max(0, depth - 1)
        elif depth == 0:
            out.append(c)
    return "".join(out)


def _infer_api_doc_identifier(src: str, off: int) -> str | None:
    """api_doc 컨텍스트 전용: Zod .describe() 체인과 OpenAPI 객체 리터럴의 상위 필드명·표준 타입을 안전하게 뽑는다."""
    qpos = max(0, off - 1)
    tail = src[max(0, qpos - 30) : qpos]
    # 1) Zod 체인: field: z.boolean().nullable().describe("...")
    if m := _DESCRIBE_BEFORE.search(tail):
        cur = max(0, qpos - 30) + m.start() - 1
        last_method: str | None = None
        for _ in range(12):
            while cur >= 0 and src[cur].isspace():
                cur -= 1
            if cur < 0:
                break
            if src[cur] == ")":
                op = _skip_balanced_back(src, cur)
                if op < 0:
                    break
                cur = op - 1
                while cur >= 0 and src[cur].isspace():
                    cur -= 1
            end_id = cur + 1
            while cur >= 0 and (src[cur].isalnum() or src[cur] in "_$"):
                cur -= 1
            name = src[cur + 1 : end_id]
            if not name:
                break
            if name == "z" and last_method is not None:
                before_z = src[max(0, cur - 80) : cur + 1]
                if km := _OBJ_KEY_BEFORE.search(before_z):
                    key = km.group(1)
                    if key.lower() not in _API_STRUCT_KEYS and key.lower() not in _GENERIC_KEYS and not key.isdigit():
                        ztype = _STD_TYPES.get(last_method.lower())
                        return f"{key} ({ztype})" if ztype else key
                return None
            last_method = name
            while cur >= 0 and src[cur].isspace():
                cur -= 1
            if cur >= 0 and src[cur] == ".":
                cur -= 1
                continue
            break

    # 2) OpenAPI 객체 리터럴: field: { type: "boolean", description: "..." }
    before = src[max(0, qpos - 80) : qpos]
    if km := _OBJ_KEY_BEFORE.search(before):
        if km.group(1).lower() in ("description", "summary"):
            brace = _find_enclosing_brace(src, qpos)
            if brace >= 0:
                before_brace = src[max(0, brace - 80) : brace]
                if pm := _OBJ_KEY_BEFORE.search(before_brace):
                    pkey = pm.group(1)
                    if pkey.lower() not in _API_STRUCT_KEYS and pkey.lower() not in _GENERIC_KEYS and not pkey.isdigit():
                        shallow = _strip_nested_groups(src[brace + 1 : qpos])
                        tm = _SHALLOW_TYPE.search(shallow)
                        otype = _STD_TYPES.get(tm.group(1).lower()) if tm else None
                        return f"{pkey} ({otype})" if otype else pkey
    return None


def _infer_code_identifier(src: str, off: int, kind: Kind) -> str | None:
    """문자열 바로 앞의 키·속성·헬퍼 첫 인자·JSX 태그 이름을 구조화 식별자로 뽑는다."""
    if kind == "jsx_text":
        gt = src.rfind(">", max(0, off - 60), off)
        if gt >= 0 and not src[gt + 1 : off].strip():
            lt = src.rfind("<", max(0, gt - 300), gt)
            if lt >= 0:
                m = _JSX_OPEN_TAG.match(src, lt, gt + 1)
                if m:
                    return m.group(1)
        return None
    qpos = max(0, off - 1)
    before = src[max(0, qpos - 140) : qpos]
    for pat in (_HELPER_ARG_BEFORE, _JSX_PROP_BEFORE):
        if m := pat.search(before):
            return m.group(1)
    if m := _OBJ_KEY_BEFORE.search(before):
        key = m.group(1)
        return None if key.lower() in _GENERIC_KEYS else key
    return None


def _scan_json(src: str) -> list[tuple[str, int, Kind, str | None]] | None:
    try:
        data = json.loads(src)
    except ValueError:
        return None
    out: list[tuple[str, int, Kind, str | None]] = []
    cursor = 0

    def walk(v, keys: list[str], parent: dict | None = None) -> None:
        nonlocal cursor
        if isinstance(v, dict):
            for k, x in v.items():
                walk(x, [*keys, k], v)
        elif isinstance(v, list):
            for x in v:
                walk(x, keys, None)
        elif isinstance(v, str):
            enc = json.dumps(v, ensure_ascii=False)
            pos = src.find(enc, cursor)
            if pos < 0:
                pos = src.find(enc)
            if pos >= 0:
                cursor = pos + len(enc)
            ident: str | None = None
            if parent and keys:
                last = keys[-1]
                if isinstance(parent.get("name"), str) and isinstance(parent.get("in"), str) and last == "description":
                    ident = f"{parent['in']}:{parent['name']}"
                elif isinstance(parent.get("operationId"), str) and last in ("summary", "description"):
                    ident = f"{parent['operationId']}.{last}"
            if ident is None and keys:
                ident = ".".join(keys[-3:])
            out.append((v, max(pos, 0) + 1, "json_value", ident))

    walk(data, [])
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


def _extract(path: Path, src: str) -> list[tuple[str, int, Kind, str | None]]:
    if Path(path).suffix == ".json":
        got = _scan_json(src)
        if got is not None:
            return got
    return [(t, off, kind, _infer_code_identifier(src, off, kind)) for t, off, kind in _scan_code(src, jsx=Path(path).suffix not in _NO_JSX)]


_PLAIN_END = re.compile(r"[가-힣](?<!니)다[.)\s]*$")  # 한다체 종결(~한다, ~없다): 화면 문구가 아니라 로그·주석투
_TEMPLATE_EXPR = re.compile(r"\$\{[^}]*\}")
_ENV_NAME = re.compile(r"\b[A-Z][A-Z0-9]*_[A-Z0-9_]{3,}\b")
_CLI_HELP = re.compile(r"--[a-z][\w-]+|^\s{2,}\S+\s{2,}")


def is_dev_string(text: str) -> bool:
    """개발자가 읽는 문자열(로그, 명령줄 도움말, 환경변수 설명, 에이전트 지시문)인가. 화면 문구 검수 대상에서 뺀다."""
    if _PLAIN_END.search(text.strip()) or _CLI_HELP.search(text):
        return True
    return bool(_ENV_NAME.search(_TEMPLATE_EXPR.sub("", text)))


def _classify_surface(path: Path, comp: str, snippet: str) -> str:
    if comp == "api_doc":
        return "api_doc"
    parts = {p.lower() for p in Path(path).parts[:-1]}
    if parts & _INTERNAL_TOOL_DIRS or "migrator" in Path(path).as_posix().lower():
        return "internal_tool"
    if re.search(r"\b(?:issue|issues\.push)\s*\(", snippet) and ("sheet" in snippet or "importKey" in snippet or "legacyKey" in snippet):
        return "internal_tool"
    return "web_ui"


def _collect_label_maps(src: str) -> dict[str, str]:
    maps: dict[str, str] = {}
    for m in _LABEL_MAP_RE.finditer(src):
        name, body = m.group(1), " ".join(m.group(2).split())
        if HANGUL.search(body):
            maps[name] = body[:180]
    return maps


_GENERIC_TAGS = frozenset({"p", "a", "b", "i", "span", "div", "li", "ul", "ol", "td", "th", "tr", "h1", "h2", "h3", "h4", "label", "section", "article"})


def _build_context(
    path: Path, lines: list[str], line: int, surface: str, ident: str | None, label_maps: dict[str, str]
) -> str:
    window = "\n".join(lines[max(0, line - 6) : line + 5])
    meta = [f"파일: {Path(path).name}", _SURFACE_LABEL.get(surface, surface)]
    if ident and surface != "api_doc" and ident.lower() not in _GENERIC_TAGS:
        meta.append(f"키: {ident}")
    extras: list[str] = []
    # 창 안에서 참조하는 한글 라벨 맵(예: JOB_KO[k]) 정의를 함께 붙인다
    for map_name, map_body in label_maps.items():
        if map_name in window:
            extras.append(f"참고 라벨({map_name}): {map_body}")
            break
    # 창 바로 위쪽(6~20줄 전)에 섹션 제목(<h1>~<h4>)이 있으면 추가
    if not _HEADING_RE.search(window):
        above = "\n".join(lines[max(0, line - 20) : max(0, line - 6)])
        headings = _HEADING_RE.findall(above)
        if headings:
            extras.append(f"섹션: {headings[-1].strip()}")
    header = "[" + " · ".join(meta) + "]"
    parts = [header, *extras, window]
    return "\n".join(p for p in parts if p)


def extract_strings(
    path: Path, full_text: str, changed_text: str | None = None, *, include_api_docs: bool = False
) -> list[Found]:
    if _GENERATED_HEAD.search(full_text[:600]):
        return []
    is_openapi_json = Path(path).suffix == ".json" and bool(_OPENAPI_JSON_HEAD.search(full_text[:600]))
    if is_openapi_json and not include_api_docs:
        return []
    file_is_api_doc = is_openapi_json or is_api_doc_file(path)
    lo, hi, src = 0, len(full_text), full_text
    snippet_only = False
    if changed_text is not None:
        pos = full_text.find(changed_text)
        if pos >= 0:
            lo, hi = pos, pos + len(changed_text)
        else:
            src, lo, hi, snippet_only = changed_text, 0, len(changed_text), True
    api_spans = [] if Path(path).suffix == ".json" else _api_decorator_spans(src)
    label_maps = {} if Path(path).suffix == ".json" else _collect_label_maps(src)
    lines = src.splitlines()
    seen: set[tuple[str, int]] = set()
    out: list[Found] = []
    for text, off, kind, ident in _extract(path, src):
        if not (lo <= off < hi) or not HANGUL.search(text):
            continue
        if kind in ("string", "template") and _is_comparison(src, off, text):
            continue
        in_api_dec = any(s <= off < e for s, e in api_spans)
        if in_api_dec and not include_api_docs and not file_is_api_doc:
            continue
        if is_dev_string(text) and not (in_api_dec or file_is_api_doc):  # API 문서는 한다체가 정상: 따로 다룬다
            continue
        line = _line_of(src, off)
        if _skip(lines, line, text):
            continue
        shown_line = 0 if snippet_only else line
        if (text, shown_line) in seen:
            continue
        seen.add((text, shown_line))
        comp = "api_doc" if (file_is_api_doc or in_api_dec) else "auto"
        if comp == "api_doc" and ident is None and kind in ("string", "template"):
            ident = _infer_api_doc_identifier(src, off)
        window = "\n".join(lines[max(0, line - 6) : line + 5])
        surface = _classify_surface(path, comp, window)
        ctx = _build_context(path, lines, line, surface, ident, label_maps)
        out.append(Found(text=text, line=shown_line, context=ctx, kind=kind, identifier=ident, component_type=comp, surface=surface))
    return out


def count_open(path: Path, original: str) -> int:
    """파일에 아직 남아 있는(koux-ignore 아닌) 문구 중 원문과 정확히 같은 것의 개수."""
    try:
        full = Path(path).read_text(encoding="utf-8")
    except OSError:
        return 0
    return sum(1 for f in extract_strings(Path(path), full, include_api_docs=True) if f.text == original)
