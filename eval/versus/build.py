"""맞대결 문항 만들기. usage: build.py <repo> <cutoff YYYY-MM-DD> <work dir> [n_pos] [n_neg]

양성: 컷오프 이후 사람이 고친 화면 문구의 '고치기 전' (고친 결과가 HEAD까지 살아남고, 자리표시자·숫자·부정이 그대로인 것).
음성: 컷오프 스냅숏에도 HEAD에도 있고 기록에서 한 번도 고쳐지지 않은 화면 문구.
API 문서·내부 도구 문구는 뺀다. 문맥(주변 코드)은 넣지 않는다: 정답 문구가 새어 들어간다.
원본 문구는 work dir(.private-data)에만 쓴다."""
import difflib, json, random, re, subprocess, sys, tarfile, io
from functools import lru_cache
from pathlib import Path

from koux.hooks.extract import extract_strings, is_target, is_test_file
from koux.placeholders import placeholder_multiset, protect
from koux.profile import PROFILE_SKIP_DIRS, _files, _profile_target
from koux.projectcfg import load_project_config

repo, cutoff, work = Path(sys.argv[1]).resolve(), sys.argv[2], Path(sys.argv[3])
n_pos, n_neg = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (150, 150)  # noqa
work.mkdir(parents=True, exist_ok=True)
STR = re.compile(r"""["'`]([^"'`\n]*[가-힣][^"'`\n]*)["'`]""")
NEG = re.compile(r"않|없|못하|못 |아니|불가|금지|말고")


def ui_strings(root: Path, tracked: bool = True) -> set[str]:
    cfg, out = load_project_config(root), set()
    # 스냅숏은 gitignore된 작업 폴더 안이라 git ls-files가 비어 있다: 파일 시스템을 직접 훑는다
    for p in _files(root) if tracked else (q for q in root.rglob("*") if q.is_file()):
        if not _profile_target(p, root, cfg):
            continue
        try:
            src = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        out |= {f.text for f in extract_strings(p, src) if f.component_type != "api_doc" and f.surface == "web_ui"}
    return out


def pairs() -> list[dict]:
    cfg = load_project_config(repo)

    @lru_cache(None)
    def ok(f: str) -> bool:
        p = repo / f
        return is_target(p, cfg) and not is_test_file(p, cfg.root) and not any(d in PROFILE_SKIP_DIRS for d in Path(f).parts[:-1])

    log = subprocess.run(["git", "-C", str(repo), "log", "-p", "-U0", "--no-merges", "--format=@@C %h %cs", "--", "*.ts", "*.tsx", "*.vue", "*.jsx", "*.js",
                          ":!**/generated/**", ":!**/*.d.ts"], capture_output=True, text=True).stdout
    out, commit, date, path, minus, plus = [], None, None, None, [], []

    def flush():
        for a in minus:
            b = max(plus, key=lambda x: difflib.SequenceMatcher(None, a, x).ratio(), default=None)
            if b and a != b and 0.5 <= difflib.SequenceMatcher(None, a, b).ratio() and 0.6 <= len(b) / len(a) <= 1.6:
                out.append({"c": commit, "date": date, "file": path, "before": a, "after": b})

    for line in log.splitlines():
        if line.startswith("@@C "):
            flush(); minus, plus = [], []; _, commit, date = line.split(" "); continue
        if line.startswith("+++ "):
            flush(); minus, plus = [], []; path = line[6:] if line.startswith("+++ b/") else None; continue
        if line.startswith("@@"):
            flush(); minus, plus = [], []; continue
        if path is None or not ok(path):
            continue
        if line.startswith("-") and not line.startswith("---"):
            minus += STR.findall(line)
        elif line.startswith("+"):
            plus += STR.findall(line)
    flush()
    return out


def same_meaning_shape(a: str, b: str) -> bool:
    return (placeholder_multiset(protect(a)[0]) == placeholder_multiset(protect(b)[0]) and re.findall(r"\d+", a) == re.findall(r"\d+", b)
            and bool(NEG.search(a)) == bool(NEG.search(b)))


rev = subprocess.run(["git", "-C", str(repo), "rev-list", "-1", f"--before={cutoff}T00:00", "HEAD"], capture_output=True, text=True).stdout.strip()
snap = work / "snap"
if not snap.exists():
    snap.mkdir()
    tarfile.open(fileobj=io.BytesIO(subprocess.run(["git", "-C", str(repo), "archive", rev], capture_output=True).stdout)).extractall(snap, filter="data")
head, old = ui_strings(repo), ui_strings(snap, tracked=False)
allp = pairs()
train_before = {p["before"] for p in allp if p["date"] < cutoff}
pos, seen = [], set()
for p in allp:
    a, b = p["before"], p["after"]
    if p["date"] < cutoff or a in seen or a in train_before or b not in head or not same_meaning_shape(a, b):
        continue
    if re.search(r"[a-z]{5,}|\$\{|=>", a) or len(a) > 90:
        continue
    seen.add(a); pos.append(p)
touched = {p["before"] for p in allp} | {p["after"] for p in allp}
neg = sorted(t for t in (head & old) - touched if not re.search(r"[a-z]{5,}|\$\{|=>|[A-Z_]{6,}", t) and len(t) <= 90)
rnd = random.Random(1)
rnd.shuffle(pos); neg = rnd.sample(neg, min(n_neg, len(neg)))
name = repo.name
items = [{"id": f"{name}-p{i}", "repo": name, "label": "pos", "text": p["before"], "gold": p["after"], "commit": p["c"]} for i, p in enumerate(pos[:n_pos])]
items += [{"id": f"{name}-n{i}", "repo": name, "label": "neg", "text": t} for i, t in enumerate(neg)]
(work / "items.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items), encoding="utf-8")
(work / "meta.json").write_text(json.dumps({"repo": str(repo), "cutoff": cutoff, "rev": rev}), encoding="utf-8")
(work / "train_pairs.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in allp if p["date"] < cutoff), encoding="utf-8")
print(f"{name} rev={rev[:8]} pairs={len(allp)} pos_candidates={len(pos)} neg_pool={len((head & old) - touched)} → pos {min(n_pos, len(pos))} neg {len(neg)}")
