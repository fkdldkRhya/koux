"""학습(컷오프 이전)에서 규칙, 시험(이후)에서 정답 쌍, 안정 문구에서 음성 셋.
usage: prep.py <work dir: pairs2.json, snap/> <repo> <cutoff YYYY-MM-DD>"""
import json, re, random, difflib, sys
from collections import Counter, defaultdict
from pathlib import Path
from koux.profile import collect_strings
from koux.projectcfg import load_project_config
S = Path(sys.argv[1]); E = Path(sys.argv[2]); CUT = sys.argv[3]
pairs = json.load(open(S/"pairs2.json"))
train = [p for p in pairs if p["date"] < CUT]; test = [p for p in pairs if p["date"] >= CUT]
PUN = ".,?!…·"
tok = lambda s: [t.strip(PUN) for t in s.split()]
def subs(a, b):
    A, B = tok(a), tok(b)
    return [(A[i1], B[j1]) for op,i1,i2,j1,j2 in difflib.SequenceMatcher(None,A,B).get_opcodes() if op=="replace" and i2-i1==1 and j2-j1==1 and A[i1] and B[j1]]
fwd, commits = Counter(), defaultdict(set)
for p in train:
    for u,v in subs(p["before"], p["after"]):
        fwd[(u,v)] += 1; commits[(u,v)].add(p["c"])
snap = [t for t,_ in collect_strings(S/"snap", load_project_config(S/"snap"))]
occ = Counter(t for s in snap for t in tok(s))
rules = []
for (u,v), n in fwd.most_common():
    hangul = len(re.findall("[가-힣]", u))
    rev = fwd[(v,u)]
    resid = occ[u] / (occ[u] + n)
    keep = n >= 3 and len(commits[(u,v)]) >= 2 and hangul >= 2 and rev * 3 < n and resid <= 0.3
    if n >= 3: print(("KEEP " if keep else "drop ") + f"{n:3} c{len(commits[(u,v)])} rev{rev} resid{resid:.2f} {u} → {v}")
    if keep: rules.append((u, v, n))
rules = rules[:30]
json.dump({u: v for u,v,_ in rules}, open(S/"rules.json","w"), ensure_ascii=False, indent=0)
# 시험 쌍: 학습 쪽 원문과 겹치지 않음, 코드처럼 보이지 않음
tb = {p["before"] for p in train}
cand = [p for p in test if p["before"] not in tb and not re.search(r"[a-z]{4,}|[{}]{2}|=>|\$\{", p["before"]) and len(p["before"]) <= 80]
random.Random(1).shuffle(cand); pos = cand[:100]
head = {t for t,_ in collect_strings(E, load_project_config(E))}
stable = sorted(set(snap) & head - {p["before"] for p in pairs} - {p["after"] for p in pairs})
stable = [t for t in stable if not re.search(r"[a-z]{4,}", t) and len(t) <= 80]
neg = random.Random(2).sample(stable, 100)
json.dump({"pos": pos, "neg": neg}, open(S/"sets.json","w"), ensure_ascii=False, indent=0)
print("train", len(train), "test", len(test), "test cand", len(cand), "stable", len(stable), "rules", len(rules), "snap strings", len(snap))
