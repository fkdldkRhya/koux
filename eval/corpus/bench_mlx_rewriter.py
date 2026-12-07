#!/usr/bin/env python3
"""Benchmark a local MLX LLM (zero-shot or LoRA-adapted) inside koux's full Engine pipeline.

Evaluates Apache-2.0 MLX rewriter candidates (with or without Layer 4 ONNX gate,
and with `verify=True` or `verify=False`) on koux evaluation JSONLs using the exact
same prompt templates, placeholder masking, deterministic guards, and scoring as
`bench_e2e_gate.py`.

Usage:
  .private-data/.venv-train/bin/python eval/corpus/bench_mlx_rewriter.py \
      --model mlx-community/Qwen3-4B-Instruct-2507-4bit \
      --eval-set eval/holdout.jsonl \
      --eval-set eval/naturalness.jsonl \
      --eval-set .private-data/corpus_v2/real_ui_sample_55.jsonl \
      --out .private-data/corpus_v2/rewriter_zeroshot_qwen3_4b.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mlx_lm import generate, load  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402
from rich.console import Console  # noqa: E402

from koux.adapters.base import ModelAdapter  # noqa: E402
from koux.config import Settings  # noqa: E402
from koux.engine import Engine  # noqa: E402
from koux.gate import load_gate  # noqa: E402
from koux.glossary import load_glossary  # noqa: E402
from koux.placeholders import placeholder_multiset  # noqa: E402
from koux.recorder import Recorder  # noqa: E402
from koux.types import ComponentType, CopyItem, Tone  # noqa: E402


class MlxLocalAdapter(ModelAdapter):
    """In-process Apple Silicon MLX adapter implementing koux's ModelAdapter."""

    name = "mlx_local"

    def __init__(self, model_id: str, adapter_path: str | None = None) -> None:
        t0 = time.perf_counter()
        self.model_id = model_id
        self.adapter_path = adapter_path
        self.model, self.tokenizer = load(model_id, adapter_path=adapter_path)
        self.load_seconds = time.perf_counter() - t0
        self.call_count = 0
        self.total_gen_seconds = 0.0
        self.total_output_chars = 0

    def reset_stats(self) -> None:
        self.call_count = 0
        self.total_gen_seconds = 0.0
        self.total_output_chars = 0

    def _format_prompt(self, messages: list[dict]) -> str:
        kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        try:
            return self.tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
        except TypeError:
            return self.tokenizer.apply_chat_template(messages, **kwargs)

    async def generate(
        self,
        messages: list[dict],
        *,
        temperature: float,
        max_tokens: int,
        json_mode: bool = False,
    ) -> str:
        prompt = self._format_prompt(messages)
        sampler = make_sampler(temp=float(temperature))
        t0 = time.perf_counter()
        out = generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=sampler,
            verbose=False,
        )
        self.call_count += 1
        self.total_gen_seconds += time.perf_counter() - t0
        self.total_output_chars += len(out)
        return out

    async def health(self) -> tuple[bool, str]:
        return True, f"mlx:{self.model_id}"


def load_eval_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


async def eval_one_dataset(
    adapter: MlxLocalAdapter,
    eval_path: Path,
    *,
    gate: Any = None,
    gate_threshold: float = 0.60,
    batch_size: int = 5,
    verify: bool = False,
) -> dict[str, Any]:
    rows = load_eval_rows(eval_path)
    glossary = load_glossary()
    settings = Settings(
        _env_file=None,
        model=adapter.model_id,
        batch_size=batch_size,
        max_concurrency=1,  # single Metal GPU process
        verify=verify,
        temperature=0.0,
        gate_threshold=gate_threshold,
    )
    engine = Engine(adapter, glossary, settings, Recorder("quiet", Console(quiet=True), None), gate=gate)

    by_tone: dict[Tone, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_tone[Tone(r.get("tone") or "friendly")].append(r)

    adapter.reset_stats()
    t0 = time.perf_counter()
    outcomes_by_id: dict[str, Any] = {}
    gate_totals: dict[str, Any] = {
        "checked": 0,
        "l3_hits": 0,
        "avoid_hits": 0,
        "contract_hits": 0,
        "gate_hits": 0,
        "skipped": 0,
        "to_model": 0,
        "gate_step_seconds": 0.0,
    }
    parse_failures = 0

    for tone, trows in by_tone.items():
        items = [
            CopyItem(
                id=str(r["id"]),
                text=r["text"],
                component_type=ComponentType(r.get("component_type", "general")),
                context=r.get("context"),
            )
            for r in trows
        ]
        outcomes, trace = await engine.run(
            items,
            tone,
            verify=verify,
            gate_threshold=gate_threshold if gate is not None else None,
        )
        for o in outcomes:
            outcomes_by_id[o.id] = o
            if o.fallback_reason and "파싱" in o.fallback_reason:
                parse_failures += 1
        for st in trace.steps:
            if st.name == "gate":
                for k in ("checked", "l3_hits", "avoid_hits", "contract_hits", "gate_hits", "skipped", "to_model"):
                    gate_totals[k] += int(st.data.get(k, 0))
                gate_totals["gate_step_seconds"] += st.ms / 1000.0

    wall = time.perf_counter() - t0
    tp = fp = fn = tn = ph_fail = unreviewed = 0
    row_details: list[dict[str, Any]] = []

    for r in rows:
        rid = str(r["id"])
        o = outcomes_by_id[rid]
        lbl = r.get("label") or ("keep" if r.get("expect_unchanged") else "change")
        is_change = (lbl == "change")
        if o.fallback_reason:
            unreviewed += 1
        if placeholder_multiset(r["text"]) != placeholder_multiset(o.polished):
            ph_fail += 1
        if is_change and o.changed:
            tp += 1
        elif is_change and not o.changed:
            fn += 1
        elif not is_change and o.changed:
            fp += 1
        else:
            tn += 1
        row_details.append(
            {
                "id": rid,
                "label": lbl,
                "tone": r.get("tone") or "friendly",
                "component_type": r.get("component_type", "general"),
                "text": r["text"],
                "polished": o.polished,
                "changed": o.changed,
                "reason": o.reason,
                "fallback": o.fallback_reason,
            }
        )

    recall = tp / max(1, tp + fn)
    precision = tp / max(1, tp + fp)
    f1 = (2 * tp) / max(1, 2 * tp + fp + fn)
    overcorr = fp / max(1, fp + tn)

    return {
        "eval_set": str(eval_path),
        "n": len(rows),
        "change_total": tp + fn,
        "keep_total": fp + tn,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "f1": round(f1, 4),
        "overcorrection_rate": round(overcorr, 4),
        "placeholder_failures": ph_fail,
        "parse_failures": parse_failures,
        "unreviewed": unreviewed,
        "wall_seconds": round(wall, 2),
        "seconds_per_item": round(wall / max(1, len(rows)), 3),
        "llm_calls": adapter.call_count,
        "gate_stats": gate_totals if gate is not None else None,
        "rows": row_details,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark local MLX rewriter inside koux Engine.")
    ap.add_argument("--model", required=True, help="HuggingFace repo or local MLX model directory")
    ap.add_argument("--adapter-path", default=None, help="Optional LoRA adapter directory")
    ap.add_argument("--gate-model", default=None, help="Optional Layer 4 ONNX gate directory")
    ap.add_argument("--threshold", type=float, default=0.60)
    ap.add_argument("--batch-size", type=int, default=5)
    ap.add_argument("--verify", action="store_true", help="Enable second-pass verify (default: False)")
    ap.add_argument("--eval-set", type=Path, action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    print(f"[mlx-bench] Loading model={args.model} adapter={args.adapter_path}...", flush=True)
    adapter = MlxLocalAdapter(args.model, adapter_path=args.adapter_path)
    print(f"[mlx-bench] Model loaded in {adapter.load_seconds:.2f}s", flush=True)

    gate = None
    if args.gate_model:
        gate = load_gate(args.gate_model)
        print(f"[mlx-bench] Gate loaded: {args.gate_model} (thr={args.threshold})", flush=True)

    results: list[dict[str, Any]] = []
    agg = {"n": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0, "wall": 0.0, "calls": 0, "ph_fail": 0, "unreviewed": 0}
    for ep in args.eval_set:
        res = asyncio.run(
            eval_one_dataset(
                adapter,
                ep,
                gate=gate,
                gate_threshold=args.threshold,
                batch_size=args.batch_size,
                verify=args.verify,
            )
        )
        results.append(res)
        agg["n"] += res["n"]
        agg["tp"] += res["tp"]
        agg["fp"] += res["fp"]
        agg["fn"] += res["fn"]
        agg["tn"] += res["tn"]
        agg["wall"] += res["wall_seconds"]
        agg["calls"] += res["llm_calls"]
        agg["ph_fail"] += res["placeholder_failures"]
        agg["unreviewed"] += res["unreviewed"]
        print(
            f"  [{ep.name:24s}] wall={res['wall_seconds']:5.1f}s ({res['seconds_per_item']:.2f}s/it) | "
            f"calls={res['llm_calls']:2d} | Rec={res['recall']*100:5.1f}% ({res['tp']}/{res['change_total']}) | "
            f"Overcorr={res['overcorrection_rate']*100:4.1f}% ({res['fp']}/{res['keep_total']}) | "
            f"Prec={res['precision']*100:5.1f}% | F1={res['f1']:.3f} | ph_fail={res['placeholder_failures']} unrev={res['unreviewed']}",
            flush=True,
        )

    a_rec = agg["tp"] / max(1, agg["tp"] + agg["fn"])
    a_fpr = agg["fp"] / max(1, agg["fp"] + agg["tn"])
    a_prec = agg["tp"] / max(1, agg["tp"] + agg["fp"])
    a_f1 = (2 * agg["tp"]) / max(1, 2 * agg["tp"] + agg["fp"] + agg["fn"])
    aggregate = {
        "total_items": agg["n"],
        "tp": agg["tp"],
        "fp": agg["fp"],
        "fn": agg["fn"],
        "tn": agg["tn"],
        "recall": round(a_rec, 4),
        "precision": round(a_prec, 4),
        "f1": round(a_f1, 4),
        "overcorrection_rate": round(a_fpr, 4),
        "placeholder_failures": agg["ph_fail"],
        "unreviewed": agg["unreviewed"],
        "wall_seconds": round(agg["wall"], 2),
        "seconds_per_item": round(agg["wall"] / max(1, agg["n"]), 3),
        "llm_calls": agg["calls"],
    }
    print(
        f"  [AGGREGATE n={agg['n']:3d}       ] wall={aggregate['wall_seconds']:5.1f}s ({aggregate['seconds_per_item']:.2f}s/it) | "
        f"calls={agg['calls']:2d} | Rec={a_rec*100:5.1f}% ({agg['tp']}/{agg['tp']+agg['fn']}) | "
        f"Overcorr={a_fpr*100:4.1f}% ({agg['fp']}/{agg['fp']+agg['tn']}) | Prec={a_prec*100:5.1f}% | F1={a_f1:.3f}",
        flush=True,
    )

    payload = {
        "model": args.model,
        "adapter_path": args.adapter_path,
        "gate_model": args.gate_model,
        "threshold": args.threshold if args.gate_model else None,
        "verify": args.verify,
        "batch_size": args.batch_size,
        "load_seconds": round(adapter.load_seconds, 2),
        "aggregate": aggregate,
        "datasets": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[mlx-bench] Saved -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
