"""훅 경로 그대로 재기: koux가 짚고(모델 없음) → 에이전트가 파일을 고치고 → koux가 다시 본다.

usage: hookrun.py prepare <work root> <set>   → <work root>/hookrun/{repo, home, feedback.txt}: 문항을 메시지 파일로 만들고 편집 훅을 돌린다
       hookrun.py finish  <work root> <set>   → 에이전트가 고친 파일을 다시 훅에 넣고 채점용 out-hook-agent.json을 쓴다
스크래치 저장소는 컷오프 시점에 koux init을 돌린 상태(프로필·팀 교체 규칙·수정 예시·팀 탐지기)다. 원래 저장소는 읽기만 한다."""
import json, random, shutil, subprocess, sys, time
from pathlib import Path

import koux.hooks.core as core
from koux import teamgate
from koux.config import Settings
from koux.history import edit_examples, replacements
from koux.hooks import worker
from koux.hooks.agents.base import EditedFile, EditEvent
from koux.hooks.state import SessionState
from koux.profile import collect_strings, punctuation_habits
from koux.projectcfg import load_project_config, write_auto_block

MODE, ROOT, SET = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
import os

# 스크래치 저장소는 점(.)으로 시작하는 폴더 밖에 둔다: koux는 숨김 폴더의 파일을 검수 대상으로 보지 않는다
D, W = ROOT / SET, Path(os.environ.get("VERSUS_SCRATCH") or (Path.home() / "koux-hookrun"))
repo, home, f = W / "repo", W / "home", W / "repo" / "src" / "messages.ts"
s = Settings(_env_file=None, home=home, gate_model=Path(".private-data/corpus_v2/encoder_v6_onnx").resolve(), hook_rewriter="agent")
core.spawn_worker = lambda jp: None
items = [json.loads(l) for l in (D / "items.jsonl").open(encoding="utf-8")]


def run_hook() -> float:
    t0 = time.time()
    core.handle_edit(EditEvent("agent", "s1", repo, [EditedFile(f, None)]), s)
    for jp in sorted((home / "jobs").glob("*.json")):
        with SessionState.locked(home, "agent", "s1", str(repo)) as st:
            running = st.jobs[worker.load_job(jp)["job_id"]].status == "running"
        if running:
            worker.process(jp, s)
    return time.time() - t0


def pending():
    with SessionState.locked(home, "agent", "s1", str(repo)) as st:
        return list(st.pending.values())


if MODE == "prepare":
    shutil.rmtree(W, ignore_errors=True)
    (repo / "src").mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    m = json.loads((D / "meta.json").read_text())
    src, snap = Path(m["repo"]), D / "snap"
    cur = [t for t, _ in collect_strings(snap, load_project_config(snap))]
    held = {x["text"] for x in items}
    prof = json.loads((D / "profile-local.json").read_text(encoding="utf-8"))
    prof["replacements"] = replacements(src, load_project_config(src), m["rev"], current=cur)
    prof["edit_examples"] = edit_examples(src, load_project_config(src), m["rev"])
    prof["punct"] = punctuation_habits(cur)
    write_auto_block(repo / ".koux.yaml", prof)
    tg = teamgate.build(src, load_project_config(src), m["rev"], current=[t for t in cur if t not in held])
    if tg:
        tg.save(teamgate.gate_path(home, repo))
    order = items[:]
    random.Random(5).shuffle(order)
    f.write_text("".join(f"export const M{i:03d} = {json.dumps(x['text'], ensure_ascii=False)}; // {x['id']}\n" for i, x in enumerate(order)), encoding="utf-8")
    dt = run_hook()
    p = pending()
    pos = {x["text"] for x in items if x["label"] == "pos"}
    (W / "feedback.txt").write_text(core.render_feedback(p, repo), encoding="utf-8")
    (W / "flagged.json").write_text(json.dumps([{"text": q.original, "exact": q.exact, "soft": q.soft, "reason": q.reason} for q in p], ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{dt:.1f}s | 짚음 {len(p)}: 양성 {sum(q.original in pos for q in p)}/{len(pos)} · 음성 {sum(q.original not in pos for q in p)}/{len(items) - len(pos)} | "
          f"정확한 수정안 {sum(q.exact for q in p)} · 반드시 {sum(not q.exact and not q.soft for q in p)} · 볼 만함 {sum(q.soft for q in p)} | feedback {len((W / 'feedback.txt').read_text(encoding='utf-8'))}자")
else:
    dt = run_hook()
    now = {}
    for line in f.read_text(encoding="utf-8").splitlines():
        if " // " in line and " = " in line:
            body, iid = line.rsplit(" // ", 1)
            now[iid.strip()] = json.loads(body.split(" = ", 1)[1].rstrip().rstrip(";"))
    rows = [{"id": x["id"], "out": now.get(x["id"], x["text"]), "fallback": None} for x in items]
    (D / "out-hook-agent.json").write_text(json.dumps({"seconds": round(dt, 1), "model": "hook+agent", "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    usage = [json.loads(l) for p in (home / "usage").glob("*.jsonl") for l in p.read_text(encoding="utf-8").splitlines()]
    rw = [u for u in usage if u["event"] == "rewritten"]
    print(f"{dt:.1f}s | 고친 문구 {sum(r['out'] != x['text'] for r, x in zip(rows, items))} | koux가 본 고쳐 쓰기 {len(rw)}: 뜻 유지 {sum(u['safe'] for u in rw)} · 뜻 빠짐 {sum(not u['safe'] for u in rw)} | 남은 지적 {len(pending())}")
    for u in rw:
        if not u["safe"]:
            print("   뜻 빠짐:", u["text"], "→", u["to"], "|", u["lost"])
