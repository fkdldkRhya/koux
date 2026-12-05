"""run.py D/F용 examples.json: 학습 쌍에서 자주 나온 교체 유형마다 가장 짧은 실제 예 + '~하시겠습니까?' 예 하나.
usage: examples.py <work dir> <cutoff YYYY-MM-DD>"""
import json, re, sys, difflib
from collections import defaultdict
from pathlib import Path
S, CUT = Path(sys.argv[1]), sys.argv[2]
train = [p for p in json.load(open(S/"pairs2.json")) if p["date"] < CUT]
PUN = ".,?!…·"; tok = lambda x: [t.strip(PUN) for t in x.split()]
by = defaultdict(list)
for p in train:
    if re.search(r"[a-z]{3,}|[{}()]", p["before"]) or len(p["before"]) > 40: continue
    A, B = tok(p["before"]), tok(p["after"])
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, A, B).get_opcodes():
        if op == "replace" and i2 - i1 == 1 and j2 - j1 == 1: by[(A[i1][:2], B[j1][:2])].append(p)
ex, seen = [], set()
for _, ps in sorted(by.items(), key=lambda kv: -len(kv[1])):
    p = min(ps, key=lambda p: len(p["before"]))
    if p["before"] not in seen:
        seen.add(p["before"]); ex.append((p["before"], p["after"]))
    if len(ex) == 8: break
q = [p for p in train if p["before"].endswith("하시겠습니까?") and p["after"].endswith("까요?") and "{" not in p["before"]]
if q:
    b = min(q, key=lambda p: len(p["before"])); ex.append((b["before"], b["after"]))
json.dump(ex, open(S/"examples.json", "w"), ensure_ascii=False)
