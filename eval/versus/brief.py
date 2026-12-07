"""팀 기준 요약(brief) 만들기: 컷오프 이전 수정 기록 + 스냅숏 프로필. usage: brief.py <work root>
→ <repo>/brief.json {"rules": {전: 후}, "examples": [[전, 후]], "guidance": [...]}  (실험용: 채택되면 koux init으로 옮긴다)"""
import difflib, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path

from koux.projectcfg import load_project_config, project_overrides

ROOT = Path(sys.argv[1])
PUN = ".,?!…·"
tok = lambda s: [t.strip(PUN) for t in s.split()]


def subs(a, b):
    A, B = tok(a), tok(b)
    return [(A[i1], B[j1]) for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, A, B).get_opcodes() if op == "replace" and i2 - i1 == 1 and j2 - j1 == 1 and A[i1] and B[j1]]


for d in sorted(ROOT.iterdir()):
    if not (d / "train_pairs.jsonl").exists():
        continue
    train = [json.loads(l) for l in (d / "train_pairs.jsonl").open(encoding="utf-8")]
    c, by = Counter(), defaultdict(list)
    for p in train:
        for s in set(subs(p["before"], p["after"])):
            c[s] += 1; by[s].append(p)
    rules = {}
    for (u, v), n in c.most_common():  # 3번 이상, 반대 방향이 드문 교체만: 음성 100개에서 오탐 0 (min2는 2)
        if n >= 3 and len(re.findall("[가-힣]", u)) >= 2 and c[(v, u)] * 3 < n and u not in rules:
            rules[u] = v
    examples, seen = [], set()
    for s, _ in c.most_common(60):  # 교체 유형마다 짧은 실제 예 하나
        p = min((p for p in by[s] if len(p["before"]) <= 50 and not re.search(r"[a-z]{4,}", p["before"])), key=lambda p: len(p["before"]), default=None)
        if p and p["before"] not in seen:
            seen.add(p["before"]); examples.append([p["before"], p["after"]])
        if len(examples) == 24:
            break
    cfg = load_project_config(d / "snap")
    prof = d / "profile-local.json"
    cfg.auto = json.loads(prof.read_text(encoding="utf-8")) if prof.exists() else None
    guidance = ((project_overrides(cfg) or {}).get("project") or {}).get("guidance", [])
    (d / "brief.json").write_text(json.dumps({"rules": rules, "examples": examples, "guidance": guidance}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(d.name, "train", len(train), "rules", len(rules), "examples", len(examples), "guidance", len(guidance))
