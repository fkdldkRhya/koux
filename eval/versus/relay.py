"""API 키 없이 'koux + 큰 모델'을 잰다: koux의 실제 프롬프트를 파일로 내보내고(dump), 에이전트가 쓴 답을 koux 검증에 다시 통과시킨다(replay).

usage: relay.py dump <work root>                      → relay-input.json (시스템 프롬프트, 저장소별 사용자 프롬프트 머리말, 문항)
       relay.py replay <work root> <answers.json> <contestant> [gate|nogate]   → <repo>/out-<contestant>.json
답 파일: {"items": [{"id", "polished", "reason"}]}. 게이트·팀 교체 규칙·검증(정보 삭제·자리표시자·말투 등)은 koux가 로컬에서 한다.
재요청(repair)에는 같은 답을 다시 주므로 검증에 걸린 수정은 원문 유지가 된다. 재확인(verify) 패스는 끈다."""
import asyncio, json, sys, time
from pathlib import Path

from koux.adapters.base import ModelAdapter
from koux.config import Settings
from koux.engine import Engine
from koux.gate import load_gate
from koux.glossary import load_glossary, merge_glossary
from koux.history import edit_examples, replacements
from koux.profile import collect_strings
from koux.projectcfg import effective_tone, load_project_config, project_overrides
from koux.prompt import MaskedItem, build_messages
from koux.types import ComponentType, CopyItem

MODE, ROOT = sys.argv[1], Path(sys.argv[2])
GATE = ".private-data/corpus_v2/encoder_v6_onnx"
import os

ONLY = os.environ.get("VERSUS_ONLY")  # 한 문항 세트만 (예: emma-hard = 길이를 맞춘 음성)
REPOS = sorted(p.name for p in ROOT.iterdir() if (p / "items.jsonl").exists() and (not ONLY or p.name == ONLY))


def project(repo: str):
    """컷오프 시점에 koux init을 돌린 것과 같은 설정: 스냅숏 프로필 + 컷오프까지의 기록에서 배운 규칙·예시."""
    d = ROOT / repo
    snap, m = d / "snap", json.loads((d / "meta.json").read_text())
    cfg, src = load_project_config(snap), Path(m["repo"])
    prof = json.loads((d / "profile-local.json").read_text(encoding="utf-8"))
    prof["replacements"] = replacements(src, load_project_config(src), m["rev"], current=[t for t, _ in collect_strings(snap, cfg)])
    prof["edit_examples"] = edit_examples(src, load_project_config(src), m["rev"])
    cfg.auto = prof
    return cfg


def items_of(repo: str) -> list[dict]:
    return [json.loads(l) for l in (ROOT / repo / "items.jsonl").open(encoding="utf-8")]


class Replay(ModelAdapter):
    name = "replay"

    def __init__(self, answers: dict[str, dict]) -> None:
        self.answers = answers

    async def generate(self, messages, *, temperature, max_tokens, json_mode=False) -> str:
        from koux.placeholders import protect

        ids = [i["id"] for i in json.loads(messages[-1]["content"].split("<items>")[1].split("</items>")[0])]
        # koux는 자리표시자를 ⟦n⟧로 가려서 보낸다. 에이전트는 원문({n})을 봤으니 답도 같은 방식으로 가린다
        return json.dumps({"items": [{**self.answers[i], "polished": protect(self.answers[i]["polished"])[0]} for i in ids if i in self.answers]}, ensure_ascii=False)

    async def health(self):
        return True, "replay"


if MODE == "dump":
    s, out = Settings(_env_file=None), {"repos": {}}
    for repo in REPOS:
        cfg = project(repo)
        g = merge_glossary(load_glossary(None), project_overrides(cfg) or {})
        tone = effective_tone(cfg, s.default_tone)
        msgs = build_messages([MaskedItem("EXAMPLE", "EXAMPLE", ComponentType.AUTO, None)], tone, g)
        out["system"] = msgs[0]["content"]
        out["repos"][repo] = {"user_prompt_head": msgs[1]["content"].split("<items>")[0],
                              "items": [{"id": x["id"], "text": x["text"], "component_type": "auto"} for x in items_of(repo)]}
    (ROOT / "relay-input.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("dumped", {r: len(v["items"]) for r, v in out["repos"].items()})
else:
    answers = {str(a["id"]): {"id": str(a["id"]), "polished": a["polished"], "reason": a.get("reason", "")}
               for a in json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))["items"]}
    who, mode = sys.argv[4], (sys.argv[5] if len(sys.argv) > 5 else "gate")  # gate | nogate | team (일반 게이트 + 팀 탐지기)
    gated = mode != "nogate"
    s = Settings(_env_file=None, verify=False, max_repair=1, log_level="quiet", result_cache_size=0)
    for repo in REPOS:
        cfg = project(repo)
        its = items_of(repo)
        team = None
        if mode == "team":  # 컷오프까지의 기록으로 학습. 시험 문항은 학습 음성에서 뺀다
            from koux import teamgate

            m = json.loads((ROOT / repo / "meta.json").read_text())
            src, held = Path(m["repo"]), {x["text"] for x in its}
            team = teamgate.build(src, load_project_config(src), m["rev"],
                                  current=[t for t, _ in collect_strings(ROOT / repo / "snap", load_project_config(ROOT / repo / "snap")) if t not in held])
            print("team gate", team.meta if team else None)
        eng = Engine(Replay(answers), load_glossary(None), s, gate=load_gate(GATE) if gated else None, team_gate=team)
        t0 = time.time()
        outs, _ = asyncio.run(eng.run([CopyItem(id=x["id"], text=x["text"], component_type=ComponentType.AUTO) for x in its],
                                      effective_tone(cfg, s.default_tone), overrides=project_overrides(cfg), use_cache=False, coalesce=False))
        rows = [{"id": o.id, "out": o.polished, "reason": o.reason, "fallback": o.fallback_reason} for o in outs]
        (ROOT / repo / f"out-{who}.json").write_text(json.dumps({"seconds": round(time.time() - t0, 1), "model": who, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(who, repo, "changed", sum(r["out"] != x["text"] for r, x in zip(rows, its)), "/", len(its), "fallback", sum(bool(r["fallback"]) for r in rows))
