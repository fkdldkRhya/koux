"""emma 기록 → 문구 전/후 쌍 (커밋 날짜·파일 포함). usage: mine2.py <repo> <out.json>"""
import re, subprocess, sys, json, difflib
from pathlib import Path
from koux.hooks.extract import is_target, is_test_file
from koux.projectcfg import load_project_config
from koux.profile import PROFILE_SKIP_DIRS
repo = Path(sys.argv[1]); cfg = load_project_config(repo)
log = subprocess.run(["git","-C",str(repo),"log","-p","-U0","--no-merges","--format=@@C %h %cs %s","--","*.ts","*.tsx","*.vue","*.jsx","*.js",":!**/generated/**",":!**/*.d.ts",":!docs/**",":!tools/**"],capture_output=True,text=True).stdout
STR = re.compile(r"""["'`]([^"'`\n]*[가-힣][^"'`\n]*)["'`]""")
from functools import lru_cache
@lru_cache(None)
def ok_path(f):
    p = repo / f
    parts = Path(f).parts[:-1]
    return is_target(p, cfg) and not is_test_file(p, cfg.root) and not any(d in PROFILE_SKIP_DIRS for d in parts) and "generated" not in f
pairs=[]; commit=date=None; path=None; minus=[]; plus=[]
def flush():
    for a in minus:
        best = max(plus, key=lambda b: difflib.SequenceMatcher(None,a,b).ratio(), default=None)
        if not best or a == best: continue
        r = difflib.SequenceMatcher(None,a,best).ratio()
        if 0.5 <= r < 1 and 0.6 <= len(best)/len(a) <= 1.6:
            pairs.append({"c":commit,"date":date,"file":path,"before":a,"after":best})
for line in log.splitlines():
    if line.startswith("@@C "):
        flush(); minus,plus=[],[]; _,commit,date,*_ = line.split(" ",3); continue
    if line.startswith("+++ "):
        flush(); minus,plus=[],[]; path = line[6:] if line.startswith("+++ b/") else None; continue
    if line.startswith("@@"): flush(); minus,plus=[],[]; continue
    if path is None or not ok_path(path): continue
    if line.startswith("-") and not line.startswith("---"): minus += STR.findall(line)
    elif line.startswith("+"): plus += STR.findall(line)
flush()
seen=set(); out=[]
for p in pairs:
    k=(p["before"],p["after"])
    if k not in seen: seen.add(k); out.append(p)
json.dump(out, open(sys.argv[2],"w"), ensure_ascii=False, indent=0)
from collections import Counter
print(len(out), "pairs"); print(sorted(Counter(p["date"][:7]+("a" if p["date"][8:]<"16" else "b") for p in out).items()))
