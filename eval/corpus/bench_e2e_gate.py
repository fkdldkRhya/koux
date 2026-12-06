"""엔드투엔드 파이프라인 벤치마크: LLM-only vs Layer 3 + KoELECTRA Gate + LLM.

실행 예 (학습 venv에서 torch/transformers + koux 소스 사용):
  PYTHONPATH=src .private-data/.venv-train/bin/python eval/corpus/bench_e2e_gate.py \
      --eval-set eval/naturalness.jsonl \
      --gate-model .private-data/corpus_v2/encoder_v4 \
      --threshold 0.65 \
      --out .private-data/corpus_v2/e2e_bench_v4.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from koux.adapters import registry
from koux.adapters.base import ModelAdapter
from koux.config import Settings
from koux.engine import Engine
from koux.gate import CopyGate, EncoderGate
from koux.glossary import load_glossary
from koux.placeholders import placeholder_multiset, protect
from koux.types import ComponentType, CopyItem, Tone


class CountingAdapter(ModelAdapter):
    """기존 어댑터를 감싸 실제 LLM 호출 횟수와 누적 호출 시간을 기록한다."""

    def __init__(self, inner: ModelAdapter) -> None:
        self._inner = inner
        self.name = inner.name
        self.call_count = 0
        self.total_call_seconds = 0.0

    async def generate(self, messages, *, temperature, max_tokens, json_mode=False) -> str:
        t0 = time.perf_counter()
        try:
            return await self._inner.generate(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
            )
        finally:
            self.call_count += 1
            self.total_call_seconds += time.perf_counter() - t0

    async def health(self) -> tuple[bool, str]:
        return await self._inner.health()


def load_eval_rows(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows


def group_by_tone(rows: list[dict[str, Any]], default_tone: Tone) -> dict[Tone, list[dict[str, Any]]]:
    groups: dict[Tone, list[dict[str, Any]]] = {}
    for row in rows:
        tone = Tone(row.get("tone") or default_tone.value)
        groups.setdefault(tone, []).append(row)
    return groups


async def run_mode(
    mode_name: str,
    rows: list[dict[str, Any]],
    settings: Settings,
    gate: CopyGate | None,
    threshold: float,
    verify: bool,
) -> dict[str, Any]:
    base_adapter = registry.create(settings.backend, settings)
    adapter = CountingAdapter(base_adapter)
    glossary = load_glossary(settings.glossary_path)
    engine = Engine(adapter, glossary, settings, recorder=None, gate=gate)

    groups = group_by_tone(rows, settings.default_tone)
    outcomes_by_id: dict[str, dict[str, Any]] = {}
    gate_stats = {
        "checked": 0,
        "l3_hits": 0,
        "avoid_hits": 0,
        "gate_hits": 0,
        "skipped": 0,
        "to_model": 0,
        "gate_step_seconds": 0.0,
    }
    scores_by_id: dict[str, float] = {}

    t0 = time.perf_counter()
    for tone, group_rows in groups.items():
        items = [
            CopyItem(
                id=str(r["id"]),
                text=r["text"],
                component_type=ComponentType(r.get("component_type", "general")),
                context=r.get("context"),
                identifier=r.get("identifier"),
            )
            for r in group_rows
        ]
        outcomes, trace = await engine.run(
            items,
            tone,
            tool="bench",
            verify=verify,
            gate_threshold=threshold,
        )
        for step in trace.steps:
            if step.name == "gate":
                d = step.data
                gate_stats["checked"] += int(d.get("checked", 0))
                gate_stats["l3_hits"] += int(d.get("l3_hits", 0))
                gate_stats["avoid_hits"] += int(d.get("avoid_hits", 0))
                gate_stats["gate_hits"] += int(d.get("gate_hits", 0))
                gate_stats["skipped"] += int(d.get("skipped", 0))
                gate_stats["to_model"] += int(d.get("to_model", 0))
                gate_stats["gate_step_seconds"] += float(step.ms) / 1000.0
                for k, v in (d.get("scores") or {}).items():
                    scores_by_id[str(k)] = float(v)
        for out in outcomes:
            outcomes_by_id[out.id] = {
                "id": out.id,
                "original": out.original,
                "polished": out.polished,
                "changed": out.changed,
                "reason": out.reason,
                "fallback_reason": out.fallback_reason,
                "verify_rule": out.verify_rule,
                "proposed": out.proposed,
            }
    wall_seconds = time.perf_counter() - t0

    tp = fp = fn = tn = 0
    placeholder_failures = 0
    unreviewed = 0
    per_item: list[dict[str, Any]] = []
    for r in rows:
        rid = str(r["id"])
        label = r.get("label")
        out = outcomes_by_id[rid]
        if out["fallback_reason"]:
            unreviewed += 1
        orig_ph = placeholder_multiset(protect(r["text"].strip())[0])
        pol_ph = placeholder_multiset(protect(out["polished"].strip())[0])
        if orig_ph != pol_ph:
            placeholder_failures += 1

        if label == "change":
            if out["changed"]:
                tp += 1
            else:
                fn += 1
        elif label == "keep":
            if out["changed"]:
                fp += 1
            else:
                tn += 1

        route = "llm_all"
        if gate is not None:
            if rid not in scores_by_id:
                route = "l3_or_avoid"
            elif scores_by_id[rid] >= threshold:
                route = "gate_pass"
            else:
                route = "gate_skip"

        per_item.append(
            {
                "id": rid,
                "label": label,
                "component_type": r.get("component_type", "general"),
                "tone": r.get("tone", settings.default_tone.value),
                "text": r["text"],
                "expected": r.get("expected"),
                "changed": out["changed"],
                "polished": out["polished"],
                "reason": out["reason"],
                "verify_rule": out["verify_rule"],
                "route": route,
                "gate_score": scores_by_id.get(rid),
            }
        )

    change_total = tp + fn
    keep_total = fp + tn
    recall = tp / change_total if change_total else 1.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    overcorrection_rate = fp / keep_total if keep_total else 0.0
    items_sent = len(rows) if gate is None else gate_stats["to_model"]

    return {
        "mode": mode_name,
        "total_items": len(rows),
        "change_total": change_total,
        "keep_total": keep_total,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "f1": round(f1, 4),
        "overcorrection_rate": round(overcorrection_rate, 4),
        "placeholder_failures": placeholder_failures,
        "unreviewed": unreviewed,
        "wall_seconds": round(wall_seconds, 2),
        "seconds_per_item": round(wall_seconds / max(1, len(rows)), 3),
        "llm_calls": adapter.call_count,
        "llm_call_seconds": round(adapter.total_call_seconds, 2),
        "items_sent_to_llm": items_sent,
        "items_skipped": len(rows) - items_sent,
        "gate_stats": gate_stats if gate is not None else None,
        "per_item": per_item,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-set", type=Path, default=ROOT / "eval" / "naturalness.jsonl")
    ap.add_argument("--gate-model", type=Path, required=True)
    ap.add_argument("--threshold", type=float, default=0.65)
    ap.add_argument("--model", type=str, default=None, help="Ollama 모델명 오버라이드 (기본: Settings().model)")
    ap.add_argument("--batch-size", type=int, default=5)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rows = load_eval_rows(args.eval_set)
    base_settings = Settings()
    updates: dict[str, Any] = {
        "batch_size": args.batch_size,
        "max_concurrency": args.concurrency,
        "verify": not args.no_verify,
        "temperature": 0.0,
    }
    if args.model:
        updates["model"] = args.model
    settings = base_settings.model_copy(update=updates)

    print(
        f"[bench] eval_set={args.eval_set} (n={len(rows)}), llm={settings.model}, "
        f"batch={settings.batch_size}, verify={settings.verify}",
        flush=True,
    )

    print("[bench] 1/2 Running LLM-only baseline...", flush=True)
    baseline = asyncio.run(
        run_mode("llm_only", rows, settings, gate=None, threshold=args.threshold, verify=settings.verify)
    )
    print(
        f"  LLM-only: wall={baseline['wall_seconds']}s | calls={baseline['llm_calls']} | "
        f"recall={baseline['tp']}/{baseline['change_total']} ({baseline['recall']*100:.1f}%) | "
        f"overcorr={baseline['fp']}/{baseline['keep_total']} ({baseline['overcorrection_rate']*100:.1f}%) | "
        f"F1={baseline['f1']:.3f}",
        flush=True,
    )

    print(f"[bench] 2/2 Loading EncoderGate({args.gate_model}) & running Gated pipeline (thr={args.threshold})...", flush=True)
    t_load = time.perf_counter()
    gate = EncoderGate(args.gate_model)
    gate_load_seconds = round(time.perf_counter() - t_load, 2)
    gated = asyncio.run(
        run_mode("l3_gate_llm", rows, settings, gate=gate, threshold=args.threshold, verify=settings.verify)
    )
    gated["gate_load_seconds"] = gate_load_seconds

    speedup = round(baseline["wall_seconds"] / max(0.01, gated["wall_seconds"]), 2)
    items_saved_pct = round(100.0 * gated["items_skipped"] / max(1, len(rows)), 1)
    calls_saved_pct = round(
        100.0 * (baseline["llm_calls"] - gated["llm_calls"]) / max(1, baseline["llm_calls"]), 1
    )
    print(
        f"  L3+Gate+LLM: wall={gated['wall_seconds']}s (speedup {speedup}x, gate_load={gate_load_seconds}s) | "
        f"calls={gated['llm_calls']} (-{calls_saved_pct}%) | "
        f"items_sent={gated['items_sent_to_llm']}/{len(rows)} (-{items_saved_pct}%) | "
        f"recall={gated['tp']}/{gated['change_total']} ({gated['recall']*100:.1f}%) | "
        f"overcorr={gated['fp']}/{gated['keep_total']} ({gated['overcorrection_rate']*100:.1f}%) | "
        f"F1={gated['f1']:.3f}",
        flush=True,
    )

    summary = {
        "eval_set": str(args.eval_set),
        "llm_model": settings.model,
        "gate_model": str(args.gate_model),
        "threshold": args.threshold,
        "verify": settings.verify,
        "batch_size": settings.batch_size,
        "speedup_x": speedup,
        "items_saved_pct": items_saved_pct,
        "llm_calls_saved_pct": calls_saved_pct,
        "llm_only": baseline,
        "l3_gate_llm": gated,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[bench] Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
