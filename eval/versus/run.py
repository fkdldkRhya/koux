"""맞대결 참가자 실행. usage: run.py <work root> <contestant> [repo ...]

참가자:
  local        koux 로컬 기본 스택 (게이트 encoder_v6 + MLX Kanana-1.5-8B) + 컷오프 스냅숏 프로필
  gemini       큰 모델 단독: 사람이 붙여 넣듯 문구 묶음과 짧은 부탁만 보낸다 (VERSUS_MODEL, VERSUS_KEY_FILE, VERSUS_BASE_URL)
  koux-remote  koux 게이트·규칙·프로필은 로컬, 리라이터만 같은 큰 모델
원본 문구와 결과는 work root(.private-data/versus)에만 둔다."""
import asyncio, json, os, sys, time
from pathlib import Path

import httpx

from koux.config import Settings
from koux.cli import build_engine
from koux.profile import build_profile
from koux.projectcfg import effective_tone, load_project_config, project_overrides
from koux.types import ComponentType, CopyItem, Tone

ROOT, WHO = Path(sys.argv[1]), sys.argv[2]
REPOS = sys.argv[3:] or sorted(p.name for p in ROOT.iterdir() if (p / "items.jsonl").exists())
GATE = os.environ.get("VERSUS_GATE", ".private-data/corpus_v2/encoder_v6_onnx")
BASE = os.environ.get("VERSUS_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai")
MODEL = os.environ.get("VERSUS_MODEL", "")
PASTE_PROMPT = ("아래는 우리 서비스 화면에 나오는 한국어 문구야. 어색하거나 고칠 데가 있는 문구는 자연스럽게 다듬어 주고, 괜찮은 문구는 그대로 둬. "
                '{n} 같은 자리표시자는 건드리지 마. 결과는 JSON으로만 답해: {"items": [{"id": "...", "text": "..."}]}\n\n')


def key() -> str:
    return Path(os.environ["VERSUS_KEY_FILE"]).read_text().strip()


def settings(remote: bool) -> Settings:
    if remote:
        return Settings(_env_file=None, backend="openai_compat", base_url=BASE, model=MODEL, api_base_key=key(), gate_model=GATE,
                        server_url=None, request_timeout=180, max_concurrency=4, log_level="quiet")
    return Settings(_env_file=None, backend="mlx", model=os.environ.get("VERSUS_LOCAL_MODEL", "KYUNGYONG/kanana-1.5-8b-instruct-2505-mlx-4Bit"),
                    gate_model=GATE, server_url=None, log_level="quiet")


async def koux(repo: str, items: list[dict], remote: bool) -> list[dict]:
    s, snap = settings(remote), ROOT / repo / "snap"
    cfg = load_project_config(snap)
    prof_path = ROOT / repo / f"profile-{'remote' if remote else 'local'}{'-v5' if WHO.endswith('-v5') else '-v2' if WHO.endswith(('-v2', '-v3', '-v4')) else ''}.json"  # -v2: 기록 교체 규칙이 든 새 프로필
    if not prof_path.exists():  # koux init을 컷오프 시점에 돌린 것과 같다
        prof = await build_profile(snap, cfg, build_engine(s, None, quiet=True), s)
        meta = ROOT / repo / "meta.json"  # 스냅숏에는 기록이 없다: 교체 규칙은 원래 저장소의 컷오프 커밋까지에서 배운다
        if WHO.endswith(("-v2", "-v5")) and meta.exists():
            from koux.history import replacements

            m = json.loads(meta.read_text())
            from koux.profile import collect_strings

            if WHO.endswith("-v5"):  # 팀이 실제로 고친 예시도 프롬프트에
                from koux.history import edit_examples

                prof["edit_examples"] = edit_examples(Path(m["repo"]), load_project_config(Path(m["repo"])), m["rev"])
            prof["replacements"] = replacements(Path(m["repo"]), load_project_config(Path(m["repo"])), m["rev"],
                                                current=[t for t, _ in collect_strings(snap, cfg)])
        prof_path.write_text(json.dumps(prof, ensure_ascii=False, indent=1), encoding="utf-8")
    cfg.auto = json.loads(prof_path.read_text(encoding="utf-8"))
    eng, tone = build_engine(s, cfg, quiet=True), effective_tone(cfg, s.default_tone)
    over, thr = project_overrides(cfg), None
    if WHO.endswith("-brief"):  # 팀 기준 요약(기록에서 뽑은 교체 규칙·실제 수정 예)을 붙이고 게이트를 끈다: 리라이터가 팀 기준을 따를 수 있는지 상한을 본다
        b = json.loads((ROOT / repo / "brief.json").read_text(encoding="utf-8"))
        proj = over.setdefault("project", {})
        proj["avoid"] = dict(list(b["rules"].items())[:30])
        if b["examples"]:
            proj["guidance"] = proj.get("guidance", []) + ["이 팀이 실제로 고친 예(같은 방향으로 고친다): " + " / ".join(f"'{a}' → '{c}'" for a, c in b["examples"][:16])]
        thr = 0.0
    if "-knn" in WHO:  # 문구마다 이 팀의 과거 수정 중 가장 비슷한 것 K개를 붙이고 게이트를 끈다: 작은 모델이 예를 보고 팀 방향을 따라가는지 본다
        import copy

        pairs = [json.loads(l) for l in (ROOT / repo / "train_pairs.jsonl").open(encoding="utf-8")]
        pairs = list({(q["before"], q["after"]): q for q in pairs if len(q["before"]) <= 80 and len(q["after"]) <= 80}.values())
        grams = lambda t: {t[i:i + n] for n in (2, 3) for i in range(len(t) - n + 1)}
        index = [(grams(q["before"]), q) for q in pairs]
        k, outs = int(os.environ.get("VERSUS_K", "6")), []
        for x in items:
            g = grams(x["text"])
            near = sorted(index, key=lambda e: -len(g & e[0]) / (len(g | e[0]) or 1))[:k]
            o = copy.deepcopy(over) or {}
            o.setdefault("project", {})["edit_examples"] = [[q["before"], q["after"]] for _, q in near]
            got, _ = await eng.run([CopyItem(id=x["id"], text=x["text"], component_type=ComponentType.AUTO)], tone, overrides=o, use_cache=False, gate_threshold=0.0)
            outs += got
        return [{"id": o.id, "out": o.polished, "reason": o.reason, "fallback": o.fallback_reason} for o in outs]
    outs, _ = await eng.run([CopyItem(id=x["id"], text=x["text"], component_type=ComponentType.AUTO) for x in items], tone,
                            overrides=over, use_cache=False, gate_threshold=thr)
    return [{"id": o.id, "out": o.polished, "reason": o.reason, "fallback": o.fallback_reason} for o in outs]


async def paste(items: list[dict]) -> list[dict]:
    out = {}
    async with httpx.AsyncClient(timeout=300, headers={"Authorization": f"Bearer {key()}"}) as c:
        for i in range(0, len(items), 20):
            chunk = items[i:i + 20]
            body = {"model": MODEL, "messages": [{"role": "user", "content": PASTE_PROMPT + json.dumps(
                [{"id": x["id"], "text": x["text"]} for x in chunk], ensure_ascii=False)}], "response_format": {"type": "json_object"}}
            for attempt in range(3):
                try:
                    r = await c.post(f"{BASE}/chat/completions", json=body)
                    r.raise_for_status()
                    for row in json.loads(r.json()["choices"][0]["message"]["content"])["items"]:
                        out[str(row["id"])] = str(row["text"])
                    break
                except Exception as e:  # noqa: BLE001
                    err = f"{type(e).__name__}: {str(e)[:120]}"
                    await asyncio.sleep(5 * (attempt + 1))
            else:
                print("chunk failed", i, err, flush=True)
    return [{"id": x["id"], "out": out.get(x["id"], x["text"]), "fallback": None if x["id"] in out else "no_answer"} for x in items]


async def main() -> None:
    for repo in REPOS:
        items = [json.loads(l) for l in (ROOT / repo / "items.jsonl").open(encoding="utf-8")]
        t0 = time.time()
        rows = await (paste(items) if WHO == "gemini" else koux(repo, items, remote=WHO.startswith("koux-remote")))
        dt = time.time() - t0
        (ROOT / repo / f"out-{WHO}.json").write_text(json.dumps({"seconds": round(dt, 1), "model": MODEL or "local", "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
        by = {x["id"]: x for x in items}
        ch = lambda lab: sum(r["out"] != by[r["id"]]["text"] for r in rows if by[r["id"]]["label"] == lab)
        print(f"{WHO} {repo}: pos changed {ch('pos')}/{sum(x['label'] == 'pos' for x in items)} neg changed {ch('neg')}/{sum(x['label'] == 'neg' for x in items)} "
              f"fallback {sum(bool(r['fallback']) for r in rows)} {dt:.0f}s", flush=True)


asyncio.run(main())
