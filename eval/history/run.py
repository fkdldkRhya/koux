"""usage: run.py <work dir> A,B,C,D,E,F
A: b2b 기본 / B: 컷오프 시점 프로필 / C: 프로필 + 기록 규칙. 양성(사람이 고친 원문) 100, 음성(안정 문구) 100.
D: B + 실제 수정 예시 / E: B를 formal 톤으로 / F: E + 예시 (examples.json)."""
import asyncio, json, sys, time, difflib
from collections import Counter
from pathlib import Path
from koux.config import Settings
from koux.projectcfg import load_project_config, project_overrides, effective_tone
from koux.profile import build_profile
from koux.cli import build_engine
from koux.types import CopyItem, ComponentType, Tone
S = Path(sys.argv[1]); configs = sys.argv[2].split(",")
sets = json.load(open(S/"sets.json")); rules = json.load(open(S/"rules.json"))
s = Settings()
snapcfg = load_project_config(S/"snap")
prof_path = S/"snap-profile.json"
if not prof_path.exists():
    eng = build_engine(s, snapcfg, quiet=True)
    json.dump(asyncio.run(build_profile(S/"snap", snapcfg, eng, s)), open(prof_path,"w"), ensure_ascii=False, indent=1)
prof = json.load(open(prof_path)); print("profile", json.dumps({k: prof[k] for k in ("strings","quality","tone")}, ensure_ascii=False))
PUN = ".,?!…·"; tok = lambda x: [t.strip(PUN) for t in x.split()]
def subs(a, b):
    A, B = tok(a), tok(b)
    return [(" ".join(A[i1:i2]), " ".join(B[j1:j2])) for op,i1,i2,j1,j2 in difflib.SequenceMatcher(None,A,B).get_opcodes() if op != "equal"]
def cls(p, out):
    if out == p["after"]: return "exact"
    if out == p["before"]: return "untouched"
    want = subs(p["before"], p["after"]); got = set(subs(p["before"], out))
    hit = sum(1 for w in want if w in got or (w[1] and w[1] in out and (not w[0] or w[0] not in out)))
    return "partial" if hit else "other"
for name in configs:
    cfg = load_project_config(S/"snap")
    if name in ("B","B2","C"): cfg.auto = prof
    if name == "G": cfg.auto = json.load(open(S/"snap-profile-endings.json"))  # B + 저장소 끝맺음
    if name == "C": cfg.avoid = dict(rules)
    if name in ("E","F"): cfg.auto = {**prof, "tone": {**prof["tone"], "value": "formal"}}
    if name in ("D",): cfg.auto = prof
    over = project_overrides(cfg); tone = effective_tone(cfg, Tone.B2B)
    if name in ("D","F"):
        ex = json.load(open(S/"examples.json"))
        over["project"]["guidance"] = over["project"].get("guidance", []) + ["이 프로젝트에서 사람이 실제로 고친 예(같은 방향으로 고친다): " + " / ".join(f"'{a}' → '{b}'" for a, b in ex)]
    eng = build_engine(s, cfg, quiet=True)
    texts = [p["before"] for p in sets["pos"]] + sets["neg"]
    items = [CopyItem(id=str(i), text=t, component_type=ComponentType.AUTO) for i, t in enumerate(texts)]
    t0 = time.time(); outs, _ = asyncio.run(eng.run(items, tone, overrides=over)); dt = time.time() - t0
    pos = [(p, o.polished) for p, o in zip(sets["pos"], outs[:100])]
    neg = [(t, o.polished, o.reason) for t, o in zip(sets["neg"], outs[100:])]
    c = Counter(cls(p, o) for p, o in pos)
    noun = sum(1 for p, o in pos if o != p["before"] and o.rstrip(".").endswith(("없음","불가","함","됨","안 함")) and not p["after"].rstrip(".").endswith(("없음","불가","함","됨")))
    over_n = sum(1 for t, o, _ in neg if o != t)
    fb = sum(1 for o in outs if o.fallback_reason)
    print(f"[{name}] tone={tone.value} pos: {dict(c)} noun-shortened={noun} | neg changed={over_n}/100 | fallback={fb} | {dt:.0f}s", flush=True)
    json.dump({"pos": [{**p, "koux": o, "k": cls(p, o)} for p, o in pos], "neg": [{"text": t, "koux": o, "reason": r} for t, o, r in neg]},
              open(S/f"res-{name}.json","w"), ensure_ascii=False, indent=1)
