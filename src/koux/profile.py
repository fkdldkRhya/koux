"""저장소의 기존 문구로 프로젝트 프로필을 만든다: 말투·단어 관례, 품질 점수, 중요 용어 후보.

세는 일은 코드가 하고, LLM은 품질 표본 검수와 용어 후보 고르기에만 쓴다.
"""

import json
import os
import random
import re
import subprocess
from collections import Counter, defaultdict
import sys
from datetime import date
from pathlib import Path

from koux.adapters.base import AdapterError
from koux.config import Settings
from koux.hooks.extract import extract_strings, is_target, is_test_file
from koux.jsonparse import extract_json
from koux.prompt import _template
from koux.projectcfg import CONFIG_NAME, MAX_SAMPLES, MAX_TERMS, MIN_STRINGS, ProjectConfig, load_project_config, write_auto_block
from koux.types import ComponentType, CopyItem, Tone

_TRAIL = ".!?…~ \t\n)\"'」』"
_HAPSHO = re.compile(r"(니다|니까|십시오)$")
_HAEYO = re.compile(r"(?<![세필중주수개소])요$")  # ~세요는 두 말투 모두, 필요·중요·주요·수요·개요·소요는 명사
STYLE_TONE = {"haeyo": Tone.FRIENDLY, "hapsho": Tone.B2B}
WORD_GROUPS: list[list[str]] = [
    ["삭제", "제거"], ["수정", "편집"], ["업로드", "올리기"], ["다운로드", "내려받기"], ["로그인", "로그 인"],
    ["회원가입", "가입하기"], ["설정", "환경설정"], ["검색", "찾기"], ["불러오기", "가져오기"], ["보내기", "전송"],
]
MIN_WORD_USES = 5
# 프로필은 화면 문구의 관례를 본다: 문서 목업·스크립트·도구·시드·에이전트/벤더는 빼야 표본이 UI 쪽에 모인다 (훅 검수 대상에서는 빼지 않는다)
PROFILE_SKIP_DIRS = {
    "docs", "doc", "scripts", "tools", "examples", "example", "fixtures", "mocks",
    "migrations", "seeds", "seed", ".storybook", ".claude", ".cursor", ".codex",
    ".agent", ".agents", "vendor", "deploy",
}
_WALK_SKIP_DIRS = frozenset({
    "node_modules", ".git", ".hg", ".svn", ".venv", "venv", "__pycache__", ".pytest_cache",
    "dist", "build", ".next", ".nuxt", ".output", ".cache", ".koux", ".private-data",
    "target", "vendor", "coverage", "Library", "Applications", ".Trash",
})
TERM_MIN_COUNT, TERM_MIN_FILES, TERM_POOL = 5, 3, 60
_TOKEN = re.compile(r"[가-힣A-Za-z][가-힣A-Za-z0-9-]{1,11}")
_PARTICLE = re.compile(r"(으로|에서|에게|까지|부터|이나|이랑|을|를|이|가|은|는|에|의|로|와|과|도|만)$")
# 서술어·활용형·명사형 어미로 끝나는 일반 용언(도메인 명사 후보에서 제외)
_PREDICATE_END = re.compile(
    r"(습니다|습니까|십시오|하세요|주세요|세요|해요|예요|이에요|까요|나요|어요|아요|여요|"
    r"합니다|됩니다|입니다|했습니다|됐습니다|되었습니다|바랍니다|"
    r"않는다|는다|한다|된다|없다|있다|였다|었다|았다|"
    r"않는|않은|않아|못한|못해|없음|있음|없습니다|있습니다|해주세요|"
    r"입력해|선택해|확인해|진행해|시도해)$"
)
# 어느 서비스에나 나오는 UI·문법 단어: 용어 후보에서 뺀다
_COMMON = set(
    "저장 확인 취소 삭제 수정 입력 선택 다시 시도 오류 목록 검색 등록 추가 닫기 완료 실패 성공 없습니다 있습니다 합니다 "
    "해요 했어요 주세요 하세요 사용 정보 내용 설정 변경 전체 항목 화면 페이지 버튼 이름 날짜 시간 상태 결과 처리 필요 "
    "가능 불가 요청 확인해 주세요 잠시 후 이미 새로 다음 이전 보기 열기 불러오기 내보내기 업로드 다운로드 로그인 로그아웃 "
    "없음 있음 없는 있는 다른 모든 같은 이상 이하 미만 초과 해당 관련 포함 제외 여부 경우 때문 통해 위해 대한 관한 "
    "현재 최소 최대 기본 직접 먼저 계속 모두 각각 함께 아직 이후 찾을 있을 없을".split()
)


class ProfileError(RuntimeError):
    """프로필을 만들 수 없음(모델에 닿지 않는 등)."""


def speech_style(text: str) -> str | None:
    """종결어미로 본 말투. '~세요'는 해요체·합쇼체 화면 모두 쓰므로 판정하지 않는다."""
    s = text.strip().rstrip(_TRAIL)
    if _HAPSHO.search(s):
        return "hapsho"
    if _HAEYO.search(s):
        return "haeyo"
    return None


def off_style(text: str, team_style: str | None) -> bool:
    """저장소 말투와 어긋난 문구인가. '~할까요?' 확인 질문은 합쇼체 화면에서도 쓰므로 말투로 보지 않는다(끝맺음 축에서 따로 잰다)."""
    if not team_style or text.strip().rstrip(_TRAIL).endswith("까요"):
        return False
    return speech_style(text) not in (None, team_style)


_NOUN_END = re.compile(r"(없음|있음|됨|함|불가|필요|완료|실패|중)$")
_SENT_END = re.compile(r"(다|요|오)$")


def endings(texts: list[str]) -> dict:
    """문장 종류별 끝맺음: 확인 질문(~할까요? / ~하시겠습니까?), 요청(~하세요 / ~해 주세요 / ~해 주십시오),
    세 단어 이상 문구가 문장으로 끝나는지 명사형으로 끝나는지. 값마다 (가장 많은 값, 비율, 센 수)."""
    q, r, s = [], [], []
    for t in texts:
        e = t.strip().rstrip(" .!…")
        if e.endswith("?"):
            q.append("soft" if e.endswith("까요?") else "formal" if e.endswith("습니까?") else None)
            continue
        r.append("십시오" if e.endswith("십시오") else "주세요" if e.endswith("주세요") else "세요" if e.endswith("세요") else None)
        if len(t.split()) >= 3:
            s.append("noun" if _NOUN_END.search(e) else "sentence" if _SENT_END.search(e) else None)
    out = {}
    for name, values in (("question", q), ("request", r), ("sentence", s)):
        top, share = axis(values)
        if top:
            out[name] = {"value": top, "share": round(share, 2), "n": sum(1 for v in values if v)}
    return out


MIN_PUNCT_USES = 10


def punctuation_habits(texts: list[str]) -> dict[str, int]:
    """팀이 일부러 쓰는 문장부호(낫표·가운뎃점·줄표)와 쓰인 문구 수. 10개 이상만: 'AI체 문장부호' 규칙에서 뺀다."""
    counts = {"「」": sum("「" in t for t in texts), "·": sum("·" in t for t in texts), "—": sum("—" in t for t in texts)}
    return {k: n for k, n in counts.items() if n >= MIN_PUNCT_USES}


def axis(values: list[str | None]) -> tuple[str | None, float]:
    """(가장 많은 값, 그 비율). 값이 없는 항목은 세지 않는다."""
    c = Counter(v for v in values if v)
    if not c:
        return None, 0.0
    top, n = c.most_common(1)[0]
    return top, n / sum(c.values())


def _files(root: Path) -> list[Path]:
    try:
        out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=root, capture_output=True, text=True, check=True).stdout
        return [root / f for f in out.splitlines() if f]
    except (OSError, subprocess.CalledProcessError):
        found: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in _WALK_SKIP_DIRS]
            base = Path(dirpath)
            for fn in filenames:
                found.append(base / fn)
        return found


def _in_skip_dir(p: Path, root: Path) -> bool:
    try:
        parts = p.relative_to(root).parts[:-1]
    except ValueError:
        parts = ()
    return any(d in PROFILE_SKIP_DIRS for d in parts)


def _profile_target(p: Path, root: Path, cfg: ProjectConfig) -> bool:
    if not p.is_file() or not is_target(p, cfg) or is_test_file(p, cfg.root):
        return False
    return not _in_skip_dir(p, root)


def collect_strings(root: Path, cfg: ProjectConfig) -> list[tuple[str, str]]:
    """(문구, 처음 나온 파일). 대상 파일만, 테스트·생성 코드·비UI 폴더 제외, 같은 문구는 한 번."""
    seen: dict[str, str] = {}
    for p in _files(Path(root)):
        if not _profile_target(p, Path(root), cfg):
            continue
        try:
            src = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for f in extract_strings(p, src):
            seen.setdefault(f.text, str(p.relative_to(root)))
    return list(seen.items())


def _occurrences(root: Path, cfg: ProjectConfig) -> list[tuple[str, str]]:
    """용어 횟수는 중복을 합치지 않고 센다: (문구, 파일) 전부."""
    out = []
    for p in _files(Path(root)):
        if _profile_target(p, Path(root), cfg):
            try:
                out += [(f.text, str(p)) for f in extract_strings(p, p.read_text(encoding="utf-8"))]
            except (OSError, UnicodeDecodeError):
                continue
    return out


def _token_spans(text: str) -> list[tuple[str, int, int]]:
    out: list[tuple[str, int, int]] = []
    for m in _TOKEN.finditer(text):
        t = m.group(0)
        stripped = _PARTICLE.sub("", t) if re.match(r"[가-힣]", t) else t
        tok = stripped if len(stripped) >= 2 else t
        out.append((tok, m.start(), m.end()))
    return out


def _tokens(text: str) -> list[str]:
    return [tok for tok, _, _ in _token_spans(text)]


def _is_non_term_word(w: str) -> bool:
    return w in _COMMON or bool(_PREDICATE_END.search(w))


def _term_pool(occ: list[tuple[str, str]], *, ignore: set[str] | None = None) -> dict[str, tuple[int, int]]:
    count, files = Counter(), defaultdict(set)
    for text, f in occ:
        spans = _token_spans(text)
        grams = [tok for tok, _, _ in spans]
        # 원문에서 공백으로만 바로 이어진 인접 토큰만 바이그램으로 묶는다("찾을 수 없습니다" → "찾을 없습니다" 방지)
        for (a, _, end_a), (b, start_b, _) in zip(spans, spans[1:]):
            gap = text[end_a:start_b]
            if gap and gap.strip() == "":
                grams.append(f"{a} {b}")
        for g in grams:
            count[g] += 1
            files[g].add(f)
    ignored = ignore or set()
    ok = {
        g: (n, len(files[g]))
        for g, n in count.items()
        if n >= TERM_MIN_COUNT
        and len(files[g]) >= TERM_MIN_FILES
        and g not in ignored
        and not g.isdigit()
        and not any(_is_non_term_word(w) for w in g.split())
        and not any(re.fullmatch(r"[a-z0-9-]+", w) for w in g.split())  # 소문자 영문은 코드(td, class)다
    }
    return dict(sorted(ok.items(), key=lambda kv: -kv[1][0])[:TERM_POOL])


async def _pick_terms(engine, settings: Settings, pool: dict[str, tuple[int, int]]) -> list[dict]:
    if not pool:
        return []
    adapter = getattr(engine, "adapter", None)
    if adapter is None:
        return [{"term": t, "count": n, "files": f} for t, (n, f) in list(pool.items())[:MAX_TERMS]]
    user = _template("terms.md").substitute(candidates_json=json.dumps(list(pool), ensure_ascii=False))
    try:
        raw = await adapter.generate([{"role": "user", "content": user}], temperature=settings.temperature, max_tokens=512, json_mode=True)
        picked = extract_json(raw).get("terms") or []
    except (AdapterError, ValueError, AttributeError):
        return []
    out = [{"term": t, "count": pool[t][0], "files": pool[t][1]} for t in dict.fromkeys(picked) if isinstance(t, str) and t in pool]
    return out[:MAX_TERMS]


def _sample(strings: list[tuple[str, str]], n: int) -> list[str]:
    """문구 수에 비례한 무작위 표본(seed 고정): 문구가 실제로 모여 있는 곳(메시지 파일 등)을 대표한다."""
    return [t for t, _ in random.Random(1).sample(strings, min(n, len(strings)))]


_COMMENT_CONCEPT = re.compile(
    r"(?:^|\s)(?://|\*)\s*([가-힣A-Za-z][가-힣A-Za-z0-9 _-]{1,20}?)\s*(?:→|=|—|:)\s*([^\n]+)"
)
_CONCEPT_CODE_NOISE = re.compile(
    r"[{};<>]|=>|!=|&&|\|\||\s[=+]\s|"
    r"\b[A-Za-z_]\w*\.[A-Za-z_]\w*\b|"        # dotted code path: meta.status, a.b
    r"\b[a-z]+_[a-z0-9_]+\b|"                 # snake_case identifier: shift_days
    r"\b[a-z]+[A-Z][A-Za-z0-9]*\b|"           # camelCase identifier: orderLineId
    r"\b[A-Z][a-z]+[A-Z][A-Za-z]*(?:Error|Exception|Dto|Props|State|Config|Service|Repo)\b|"
    r"\b(?:null|undefined|true|false|NaN|TODO|FIXME|spec\s+\d)\b"
)
_README_BADGE = re.compile(r"^\s*(?:!\[|\[!\[|<img|<p|<div|```|---+|===+|\|)")


def _balanced_brackets(s: str) -> bool:
    pairs = (("(", ")"), ("[", "]"), ("「", "」"), ("『", "』"))
    for left, right in pairs:
        depth = 0
        for ch in s:
            if ch == left:
                depth += 1
            elif ch == right:
                depth -= 1
                if depth < 0:
                    return False
        if depth != 0:
            return False
    return True


def _extract_product_summary(root: Path) -> str | None:
    """package.json description이나 README.md 첫 요약 문장에서 프로젝트 도메인 요약을 뽑는다."""
    root = Path(root)
    pkg = root / "package.json"
    if pkg.is_file():
        try:
            desc = (json.loads(pkg.read_text(encoding="utf-8")).get("description") or "").strip()
            if len(desc) >= 6:
                return desc[:140]
        except (OSError, ValueError, AttributeError):
            pass
    pyproj = root / "pyproject.toml"
    if pyproj.is_file():
        try:
            m = re.search(r'(?m)^\s*description\s*=\s*"([^"]{6,160})"', pyproj.read_text(encoding="utf-8", errors="ignore"))
            if m:
                return m.group(1).strip()[:140]
        except OSError:
            pass
    for name in ("README.md", "readme.md", "README.ko.md"):
        rd = root / name
        if not rd.is_file():
            continue
        try:
            lines = rd.read_text(encoding="utf-8", errors="ignore").splitlines()[:40]
        except OSError:
            continue
        title = ""
        for raw in lines:
            s = raw.strip()
            if not s or _README_BADGE.match(s):
                continue
            if s.startswith("#"):
                if not title:
                    title = s.lstrip("#").strip()
                continue
            s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
            s = re.sub(r"[`*_]", "", s).strip()
            if len(s) >= 8:
                return (f"{title} — {s}" if title and title.lower() not in s.lower() else s)[:140]
        if title and len(title) >= 4:
            return title[:140]
    return None


def _extract_comment_concepts(root: Path, cfg: ProjectConfig, terms: list[str]) -> dict[str, str]:
    """소스 주석의 `용어 = 설명` / `용어 → 설명` 패턴에서 깔끔한 자연어 도메인 개념 후보만 보수적으로 뽑는다."""
    if not terms:
        return {}
    root = Path(root)
    ignore = set(cfg.ignore_terms)
    term_set = {t for t in terms if t not in ignore}
    found: dict[str, str] = {}
    for p in _files(root):
        if p.suffix not in {".ts", ".tsx", ".js", ".jsx", ".vue", ".svelte", ".py", ".md"}:
            continue
        if is_test_file(p, cfg.root) or _in_skip_dir(p, root):
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for m in _COMMENT_CONCEPT.finditer(src):
            lhs = m.group(1).strip()
            if lhs not in term_set or lhs in found:
                continue
            rhs = m.group(2).split("*/", 1)[0].strip().rstrip(".,;")
            if not (6 <= len(rhs) <= 100):
                continue
            if len(re.findall(r"[가-힣]", rhs)) < 2:
                continue
            if not _balanced_brackets(rhs) or _CONCEPT_CODE_NOISE.search(rhs):
                continue
            found[lhs] = rhs
            if len(found) >= 12:
                return found
    return found


async def build_profile(root: Path, cfg: ProjectConfig, engine, settings: Settings) -> dict:
    """.koux.yaml의 auto: 블록에 쓸 프로필."""
    progress = getattr(engine, "_on_progress", None)
    if callable(progress):
        progress("Scanning repository files…")
    strings = collect_strings(root, cfg)
    head = {"generated": date.today().isoformat(), "strings": len(strings)}
    if len(strings) < MIN_STRINGS:
        return {**head, "insufficient": True}
    texts = [t for t, _ in strings]
    style, consistency = axis([speech_style(t) for t in texts])
    judge_tone = STYLE_TONE.get(style, settings.default_tone)  # 저장소 자신의 말투로 판정: 기본 톤과 달라서 고친 것은 품질 감점이 아니다

    sample = _sample(strings, settings.profile_sample)
    items = [CopyItem(id=str(i), text=t, component_type=ComponentType.AUTO) for i, t in enumerate(sample)]
    if callable(progress):
        target = getattr(engine, "target_label", None) or settings.model
        progress(f"Found {len(strings)} Korean UI strings — evaluating {len(items)} samples via {target}…")
    outs, _ = await engine.run(items, judge_tone, verify=True, include_reason=False)
    judged = [o for o in outs if not o.fallback_reason]
    if not judged:
        reasons = {(o.fallback_reason or "").split(":")[0] for o in outs}
        raise ProfileError("모델에 연결하지 못했어요" if "model_unavailable" in reasons else f"표본 검수에 모두 실패했어요 ({', '.join(sorted(reasons))})")
    clean_count = sum(not o.changed for o in judged)
    sample_count = len(judged)
    q = clean_count / sample_count if sample_count else 0.0
    quality = round(min(1.0, q / (1 - settings.profile_fp)), 2)

    prof = {**head, "quality": quality, "sample_clean": clean_count, "sample_total": sample_count}
    if product := _extract_product_summary(root):
        prof["product"] = product
    if style:
        prof["tone"] = {"value": STYLE_TONE[style].value, "consistency": round(consistency, 2), "follow": round(consistency * quality, 2)}
        good = [o.original for o in judged if not o.changed and speech_style(o.original) == style]
        prof["samples"] = sorted(good, key=len)[:MAX_SAMPLES]
    words = {}
    for group in WORD_GROUPS:
        uses = Counter({w: sum(w in t for t in texts) for w in group})
        total = sum(uses.values())
        if total >= MIN_WORD_USES:
            top, n = uses.most_common(1)[0]
            words[top] = round(n / total * quality, 2)
    if words:
        prof["words"] = words
    if ends := endings(texts):
        prof["endings"] = ends
    from koux.history import edit_examples, punct_dropped, replacements

    if punct := punctuation_habits(texts):
        dropped = punct_dropped(root, cfg)  # 많이 남아 있어도 팀이 지워 가는 부호는 뺀다
        if punct := {k: n for k, n in punct.items() if k not in dropped}:
            prof["punct"] = punct

    if examples := edit_examples(root, cfg):
        prof["edit_examples"] = examples

    if repl := replacements(root, cfg, current=texts):
        prof["replacements"] = repl
    from koux import teamgate

    # 팀 탐지기는 저장소가 아니라 koux 홈에 둔다(문구에서 나온 가중치라 공유하지 않는다). 기록이 적으면 만들지 않는다
    if gate := teamgate.build(root, cfg, current=texts):
        gate.save(teamgate.gate_path(settings.home, cfg.root))
        prof["team_gate"] = dict(gate.meta)
    from koux.naturalness import count_awkward

    if awkward := count_awkward(texts):
        prof["awkward"] = awkward
    if callable(progress):
        progress("Extracting domain terminology…")
    pool = _term_pool(_occurrences(root, cfg), ignore=set(cfg.ignore_terms))
    term_candidates = await _pick_terms(engine, settings, pool)
    prof["term_candidates"] = term_candidates
    if concepts := _extract_comment_concepts(root, cfg, [c["term"] for c in term_candidates]):
        prof["concepts"] = concepts
    return prof


REFRESH_DAYS = 7
REFRESH_CHANGE = 0.2


def needs_refresh(cfg: ProjectConfig, string_count: int, today: date) -> bool:
    """auto 블록이 7일 이상 지났거나 문구 수가 20% 이상 바뀌었으면 다시 만든다."""
    a = cfg.auto or {}
    try:
        age = (today - date.fromisoformat(str(a.get("generated")))).days
    except ValueError:
        return True
    before = a.get("strings") or 0
    return age >= REFRESH_DAYS or abs(string_count - before) >= REFRESH_CHANGE * max(before, 1)


def main() -> None:
    """훅이 띄우는 백그라운드 갱신: python -m koux.profile <저장소>. 필요할 때만 auto 블록을 다시 쓴다."""
    import asyncio

    from koux.cli import _RemoteProfileEngine, build_engine
    from koux.hooks.log import hook_log

    settings = Settings()
    try:
        cfg = load_project_config(Path(sys.argv[1]))
        if cfg.auto is None or not needs_refresh(cfg, len(collect_strings(cfg.root, cfg)), date.today()):
            return
        engine = (
            _RemoteProfileEngine(settings.server_url, settings)
            if settings.server_url
            else build_engine(settings, None, quiet=True)
        )
        prof = asyncio.run(build_profile(cfg.root, cfg, engine, settings))
        write_auto_block(cfg.root / CONFIG_NAME, prof)
        hook_log(settings, f"profile refreshed {cfg.root} strings={prof['strings']}")
    except Exception as e:
        hook_log(settings, f"profile refresh failed: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
