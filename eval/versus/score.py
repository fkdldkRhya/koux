"""맞대결 채점. usage: score.py <work root> <contestant> [...]   (out-<contestant>.json 또는 paste-output.json=bigmodel)"""
import difflib, json, math, sys
from pathlib import Path

ROOT, WHO = Path(sys.argv[1]), sys.argv[2:]
PUN = ".,?!…·"
tok = lambda s: [t.strip(PUN) for t in s.split()]


def subs(a: str, b: str) -> list[tuple[str, str]]:
    A, B = tok(a), tok(b)
    return [(" ".join(A[i1:i2]), " ".join(B[j1:j2])) for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, A, B).get_opcodes() if op != "equal"]


def kind(x: dict, out: str) -> str:
    """exact: 사람과 같음 / hit: 사람이 바꾼 조각 중 하나 이상을 같게 바꿈 / other: 다르게 고침 / untouched"""
    if out == x["gold"]:
        return "exact"
    if out == x["text"]:
        return "untouched"
    want, got = subs(x["text"], x["gold"]), set(subs(x["text"], out))
    return "hit" if any(w in got or (w[1] and w[1] in out and w[1] not in x["text"]) for w in want) else "other"


def ci(k: int, n: int) -> str:
    if not n:
        return "-"
    p, z = k / n, 1.96
    c, h = (p + z * z / 2 / n) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return f"{k}/{n} = {p:.0%} [{max(0, c - h):.0%}–{min(1, c + h):.0%}]"


import os

ONLY = os.environ.get("VERSUS_ONLY")
items = {}
for d in sorted(ROOT.iterdir()):
    if (d / "items.jsonl").exists() and (d.name == ONLY if ONLY else not d.name.endswith("-hard")):
        items |= {x["id"]: x for x in map(json.loads, (d / "items.jsonl").open(encoding="utf-8"))}


def load(who: str) -> dict[str, str]:
    paste = {"bigmodel": "paste-output.json", "bigmodel-brief": "paste-output-brief.json",
             "gemini": "paste-output-gemini.json", "gemini-brief": "paste-output-gemini-brief.json"}
    if ONLY and who == "gemini":  # 어려운 세트: 양성 답은 기존 파일, 새 음성 답은 hard-paste-output
        base = {r["id"]: r["text"] for r in json.loads((ROOT / paste[who]).read_text(encoding="utf-8"))}
        return base | {r["id"]: r["text"] for r in json.loads((ROOT / "hard-paste-output-gemini.json").read_text(encoding="utf-8"))}
    if who in paste:  # 에이전트로 돌린 큰 모델(붙여 넣기 / 팀 기준 요약 포함)
        f = paste[who]
        return {r["id"]: r["text"] for r in json.loads((ROOT / f).read_text(encoding="utf-8"))}
    out = {}
    for d in sorted(ROOT.iterdir()):
        if (d / f"out-{who}.json").exists() and (d.name == ONLY if ONLY else not d.name.endswith("-hard")):
            out |= {r["id"]: r["out"] for r in json.loads((d / f"out-{who}.json").read_text(encoding="utf-8"))["rows"]}
    return out


detail = {}
for who in WHO:
    outs = load(who)
    pos = [x for x in items.values() if x["label"] == "pos"]
    neg = [x for x in items.values() if x["label"] == "neg"]
    k = {x["id"]: kind(x, outs[x["id"]]) for x in pos}
    good = sum(v in ("exact", "hit") for v in k.values())
    print(f"[{who}] 사람과 같은 방향 {ci(good, len(pos))} (그중 완전 일치 {sum(v == 'exact' for v in k.values())}) · 다르게 고침 {sum(v == 'other' for v in k.values())} · "
          f"안 고침 {sum(v == 'untouched' for v in k.values())} | 음성 문구를 건드림 {ci(sum(outs[x['id']] != x['text'] for x in neg), len(neg))}")
    for repo in sorted({x["repo"] for x in items.values()}):
        p = [x for x in pos if x["repo"] == repo]; n = [x for x in neg if x["repo"] == repo]
        print(f"    {repo}: 같은 방향 {sum(k[x['id']] in ('exact', 'hit') for x in p)}/{len(p)} · 음성 건드림 {sum(outs[x['id']] != x['text'] for x in n)}/{len(n)}")
    detail[who] = {i: {"out": outs[i], "k": k.get(i)} for i in items}
(ROOT / "score-detail.json").write_text(json.dumps({"items": items, "detail": detail}, ensure_ascii=False, indent=1), encoding="utf-8")
