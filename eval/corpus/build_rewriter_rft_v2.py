#!/usr/bin/env python3
"""Build Rejection-Sampled SFT v2 (`rewriter_sft_v2`) for koux's Apache-2.0 minimal-edit rewriter.

Fixes the two root causes observed in v1 (Pre-2023 OSS raw minimal pairs):
1. Guideline alignment: Instead of supervising `friendly` / `button` / `toast` with Pre-2023
   합쇼체/피동형 OSS strings, generates candidate rewrites with 100% Apache-2.0
   `Kanana-1.5-8B-Instruct` inside `koux`'s exact `build_messages()` + `protect()` (`⟦0⟧`)
   format, then applies strict deterministic Rejection Sampling (placeholder parity, tone
   compliance, component rules, Layer 3 cleanliness, anti-passive regression, length sanity).
2. Change/Keep balance (~68% change / ~32% keep): Prevents the over-conservative "copy
   unchanged" collapse when paired with Layer 4 `encoder_v5`, while still teaching crisp
   `keep` restraint on Hard-Negatives, house-style, and active-voice formal sentences.

Strict zero-leakage guarantees:
- Excludes all `test_repos` and `usememos/memos`.
- Asserts ZERO exact text overlap against `eval/holdout.jsonl`, `eval/naturalness.jsonl`,
  `real_ui_sample_55.jsonl`, and `baseline/test.jsonl`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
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
from koux.gate import _CASUAL_END, _ends_hapsyo  # noqa: E402
from koux.glossary import load_glossary  # noqa: E402
from koux.naturalness import format_hint  # noqa: E402
from koux.placeholders import placeholder_multiset, protect  # noqa: E402
from koux.prompt import MaskedItem, build_messages  # noqa: E402
from koux.recorder import Recorder  # noqa: E402
from koux.types import ComponentType, CopyItem, Tone  # noqa: E402

VALID_REPOS = frozenset({"excalidraw/excalidraw", "wallabag/wallabag"})

_ANY_HAPSYO = re.compile(r"(?:습니다|습니까|십시오|합니다|됩니다|입니다)(?:[.!?]|\s|$)")
_ANY_HAEYO = re.compile(r"(?:해요|어요|아요|예요|이에요|세요|가요|나요|까요)(?:[.!?]|\s|$)")
_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
_BUTTON_BAD_END = re.compile(r"(?:합니다|하세요|해요|십시오|어요|아요|됩니다|습니다)[.!?]?$")
_PLACEHOLDER_BAD_END = re.compile(r"(?:\.\.\.|…|하세요|십시오|입력해요|입력합니다)[.!?]?$")
_PASSIVE_RE = re.compile(r"(?:되었습니다|됐습니다|되어집니다|되어졌|될\s*수\s*없)")
_ACTIVE_PAST_RE = re.compile(r"(?:했습니다|완료했습니다|보냈습니다|저장했습니다|삭제했습니다)")


class MlxTeacherAdapter(ModelAdapter):
    name = "mlx_teacher"

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.model, self.tokenizer = load(model_id)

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
        return generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=sampler,
            verbose=False,
        )

    async def health(self) -> tuple[bool, str]:
        return True, f"mlx:{self.model_id}"


def norm_key(s: str) -> str:
    return " ".join(s.strip().split())


def safe_component(raw: str | None) -> ComponentType:
    try:
        return ComponentType((raw or "general").strip().lower())
    except ValueError:
        return ComponentType.GENERAL


def detect_ending(text: str) -> str:
    s = text.strip()
    if _ends_hapsyo(s) or _ANY_HAPSYO.search(s):
        return "hapsyo"
    if _CASUAL_END.search(s) or _ANY_HAEYO.search(s):
        return "haeyo"
    return "noun_or_other"


def load_blocked_eval_texts(paths: list[Path]) -> set[str]:
    blocked: set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            for k in ("text", "expected", "after", "natural_ko", "awkward_ko"):
                if isinstance(r.get(k), str) and r[k].strip():
                    blocked.add(norm_key(r[k]))
    return blocked


def verify_target(
    src: str,
    tgt: str,
    component: ComponentType,
    tone: Tone,
    *,
    expect_change: bool,
) -> tuple[bool, str]:
    src = src.strip()
    tgt = tgt.strip()
    if not src or not tgt or "\n" in src or "\n" in tgt or "\ufffd" in src or "\ufffd" in tgt:
        return False, "empty_or_newline"
    if placeholder_multiset(src) != placeholder_multiset(tgt):
        return False, "placeholder_multiset"

    changed = (src != tgt)
    if expect_change and not changed:
        return False, "no_change"
    if not expect_change and changed:
        return False, "unexpected_change"

    # Length sanity for rewrites
    if changed:
        ratio = len(tgt) / max(len(src), 1)
        if ratio < 0.30 or ratio > 2.30:
            return False, "length_ratio"

    # Layer 3 cleanliness on target
    if format_hint(tgt, component) is not None:
        return False, "l3_hint_on_target"

    # Component rules on target
    if component == ComponentType.BUTTON and _BUTTON_BAD_END.search(tgt):
        return False, "button_sentence_end"
    if component == ComponentType.PLACEHOLDER and _PLACEHOLDER_BAD_END.search(tgt):
        return False, "placeholder_bad_end"

    # Tone rules on target
    end = detect_ending(tgt)
    if tone == Tone.FRIENDLY and end == "hapsyo":
        return False, "friendly_has_hapsyo"
    if tone == Tone.FORMAL and end == "haeyo":
        return False, "formal_has_haeyo"
    if tone in (Tone.B2B, Tone.FORMAL) and _EMOJI_RE.search(tgt):
        return False, "emoji_in_b2b_formal"

    # Anti-passive regression: active past -> passive
    if changed and _ACTIVE_PAST_RE.search(src) and _PASSIVE_RE.search(tgt) and not _PASSIVE_RE.search(src):
        return False, "active_to_passive_regression"

    # Anti-question hallucination: declarative source -> question target
    if changed and not src.endswith("?") and tgt.endswith("?"):
        return False, "declarative_to_question"

    return True, "ok"


def build_masked_record(
    *,
    repo: str,
    src: str,
    tgt: str,
    component: ComponentType,
    tone: Tone,
    reason: str,
    source_kind: str,
    blocked_texts: set[str],
) -> dict[str, Any] | None:
    if norm_key(src) in blocked_texts or norm_key(tgt) in blocked_texts:
        return None
    m_src, slots_src = protect(src)
    m_tgt, slots_tgt = protect(tgt)
    if len(slots_src) != len(slots_tgt):
        return None
    if slots_src and sorted(slots_src) != sorted(slots_tgt):
        return None
    if slots_src and slots_src != slots_tgt:
        remapped = tgt
        used = [False] * len(slots_src)
        for raw_tok in slots_tgt:
            idx = next((j for j, st in enumerate(slots_src) if st == raw_tok and not used[j]), None)
            if idx is None:
                return None
            used[idx] = True
            remapped = remapped.replace(raw_tok, f"⟦{idx}⟧", 1)
        m_tgt = remapped
    if placeholder_multiset(m_src) != placeholder_multiset(m_tgt):
        return None

    changed = (src != tgt)
    clean_reason = (reason or "").replace("\ufffd", "").strip() if changed else ""
    if changed and not clean_reason:
        clean_reason = "자연스러운 한국어 UI 표현으로 다듬음"
    if len(clean_reason) > 60:
        clean_reason = clean_reason[:57].rstrip() + "..."

    return {
        "repo": repo,
        "tone": tone.value,
        "component_type": component.value,
        "masked_src": m_src,
        "masked_tgt": m_tgt,
        "reason": clean_reason,
        "hint": format_hint(src, component),
        "changed": changed,
        "source_kind": source_kind,
        "has_placeholder": bool(slots_src),
    }


def pack_into_chat_samples(
    records: list[dict[str, Any]],
    *,
    glossary: Any,
    rng: random.Random,
) -> list[dict[str, Any]]:
    by_tone: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_tone[r["tone"]].append(r)

    samples: list[dict[str, Any]] = []
    batch_sizes = [1, 4, 5, 5, 5, 5]

    for tone_name, group in sorted(by_tone.items()):
        rng.shuffle(group)
        tone = Tone(tone_name)
        idx = 0
        while idx < len(group):
            bsz = rng.choice(batch_sizes)
            chunk = group[idx : idx + bsz]
            idx += len(chunk)

            masked_items: list[MaskedItem] = []
            out_items: list[dict[str, str]] = []
            for j, rec in enumerate(chunk, start=1):
                iid = str(j)
                masked_items.append(
                    MaskedItem(
                        id=iid,
                        text=rec["masked_src"],
                        component_type=ComponentType(rec["component_type"]),
                        context=None,
                        hint=rec["hint"],
                    )
                )
                out_items.append(
                    {
                        "id": iid,
                        "polished": rec["masked_tgt"],
                        "reason": rec["reason"],
                    }
                )
            messages = build_messages(masked_items, tone, glossary)
            messages.append({"role": "assistant", "content": json.dumps({"items": out_items}, ensure_ascii=False)})
            samples.append({"messages": messages})

    rng.shuffle(samples)
    return samples


async def run_rft_generation(
    teacher: MlxTeacherAdapter,
    candidates: list[dict[str, Any]],
    glossary: Any,
    cache_path: Path | None = None,
) -> list[dict[str, Any]]:
    settings = Settings(
        _env_file=None,
        model=teacher.model_id,
        batch_size=5,
        max_concurrency=1,
        verify=False,
        temperature=0.0,
    )
    engine = Engine(teacher, glossary, settings, Recorder("quiet", Console(quiet=True), None))

    cached_by_id: dict[str, dict[str, Any]] = {}
    if cache_path and cache_path.exists():
        for ln in cache_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                row = json.loads(ln)
                cached_by_id[row["id"]] = row

    by_tone: dict[Tone, list[dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        if c["id"] not in cached_by_id:
            by_tone[Tone(c["tone"])].append(c)

    results: list[dict[str, Any]] = list(cached_by_id.values())
    for tone, grp in by_tone.items():
        items = [
            CopyItem(
                id=c["id"],
                text=c["src"],
                component_type=ComponentType(c["component_type"]),
            )
            for c in grp
        ]
        t0 = time.perf_counter()
        outcomes, _ = await engine.run(items, tone, verify=False)
        elapsed = time.perf_counter() - t0
        print(f"[rft] tone={tone.value:8s} n={len(grp):3d} elapsed={elapsed:5.1f}s", flush=True)
        cmap = {c["id"]: c for c in grp}
        tone_rows: list[dict[str, Any]] = []
        for o in outcomes:
            c = cmap[o.id]
            row = {
                **c,
                "polished": o.polished,
                "reason": o.reason,
                "fallback": o.fallback_reason,
            }
            tone_rows.append(row)
            results.append(row)
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with cache_path.open("a", encoding="utf-8") as fh:
                for row in tone_rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build Rejection-Sampled SFT v2 dataset with Kanana-1.5-8B teacher.")
    ap.add_argument("--teacher-model", default="KYUNGYONG/kanana-1.5-8b-instruct-2505-mlx-4Bit")
    ap.add_argument("--mp-file", type=Path, default=Path(".private-data/corpus_v2/minimal_pairs_v5/minimal_pairs.jsonl"))
    ap.add_argument("--hn-file", type=Path, default=Path(".private-data/corpus_v2/minimal_pairs_v5/hard_neg_pairs.jsonl"))
    ap.add_argument("--triaged-file", type=Path, default=Path(".private-data/corpus_v2/triage/triaged_all.jsonl"))
    ap.add_argument("--baseline-dir", type=Path, default=Path(".private-data/corpus_v2/baseline"))
    ap.add_argument("--out", type=Path, default=Path(".private-data/corpus_v2/rewriter_sft_v2"))
    ap.add_argument("--rft-budget", type=int, default=300, help="Number of awkward UI strings to rejection-sample via teacher")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    glossary = load_glossary()

    rep = json.loads((args.baseline_dir / "rules_baseline.json").read_text(encoding="utf-8"))
    excluded_repos = set(rep.get("test_repos", [])) | {"usememos/memos"}
    blocked_texts = load_blocked_eval_texts(
        [
            ROOT / "eval" / "holdout.jsonl",
            ROOT / "eval" / "naturalness.jsonl",
            ROOT / ".private-data" / "corpus_v2" / "real_ui_sample_55.jsonl",
            args.baseline_dir / "test.jsonl",
        ]
    )

    mp_rows = [json.loads(l) for l in args.mp_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    hn_rows = [json.loads(l) for l in args.hn_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    tri_rows = [json.loads(l) for l in args.triaged_file.read_text(encoding="utf-8").splitlines() if l.strip()]

    # 1. Select diverse RFT candidates (prioritize placeholders, friendly/b2b/formal coverage, real defects)
    raw_cands: list[dict[str, Any]] = []
    seen_src: set[str] = set()

    def push_cand(repo: str, src: str, comp: ComponentType, tone: Tone, kind: str) -> None:
        s = src.strip()
        if not s or "\n" in s or repo in excluded_repos:
            return
        nk = norm_key(s)
        if nk in blocked_texts or (nk, tone.value) in seen_src:
            return
        seen_src.add((nk, tone.value))
        _, slots = protect(s)
        raw_cands.append(
            {
                "id": f"c{len(raw_cands)+1:04d}",
                "repo": repo,
                "src": s,
                "component_type": comp.value,
                "tone": tone.value,
                "source_kind": kind,
                "has_ph": bool(slots),
            }
        )

    # Real human defects first
    for r in tri_rows:
        if r.get("change_type") == "defect":
            b = (r.get("before") or "").strip()
            comp = safe_component(r.get("component_type"))
            tone = rng.choice([Tone.FRIENDLY, Tone.B2B, Tone.FORMAL])
            push_cand(r.get("repo", ""), b, comp, tone, "rft_real_defect")

    # Minimal pair awkward strings (balanced tones: ~43% friendly, ~29% b2b, ~28% formal)
    rng.shuffle(mp_rows)
    mp_ph = [r for r in mp_rows if protect(r["awkward_ko"])[1]]
    mp_no = [r for r in mp_rows if not protect(r["awkward_ko"])[1]]
    # Interleave ~40% placeholder-bearing + ~60% regular UI strings
    ph_cap = max(20, int(args.rft_budget * 0.40))
    ordered_mp = mp_ph[:ph_cap] + mp_no

    tone_cycle = [Tone.FRIENDLY, Tone.FRIENDLY, Tone.B2B, Tone.FORMAL, Tone.FRIENDLY, Tone.B2B, Tone.FORMAL]
    for i, r in enumerate(ordered_mp):
        if len(raw_cands) >= args.rft_budget:
            break
        comp = safe_component(r.get("component_type"))
        tone = tone_cycle[i % len(tone_cycle)]
        push_cand(r["repo"], r["awkward_ko"], comp, tone, "rft_minimal_pair")

    cache_path = args.out / "rft_teacher_cache.jsonl"
    print(f"[rft] Running Apache-2.0 teacher {args.teacher_model} on {len(raw_cands)} candidates (ph={sum(c['has_ph'] for c in raw_cands)})...", flush=True)
    teacher = MlxTeacherAdapter(args.teacher_model)
    rft_outs = asyncio.run(run_rft_generation(teacher, raw_cands, glossary, cache_path=cache_path))

    train_recs: list[dict[str, Any]] = []
    valid_recs: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    reject_stats: Counter[str] = Counter()

    def add_rec(rec: dict[str, Any] | None) -> None:
        if rec is None:
            return
        assert rec["repo"] not in excluded_repos
        if rec["repo"] in VALID_REPOS:
            valid_recs.append(rec)
        else:
            train_recs.append(rec)
        stats[f"{rec['source_kind']}:{'change' if rec['changed'] else 'keep'}"] += 1

    # Verify RFT outputs strictly
    for r in rft_outs:
        if r.get("fallback"):
            reject_stats[f"fallback:{r['fallback'].split(':')[0]}"] += 1
            continue
        comp = ComponentType(r["component_type"])
        tone = Tone(r["tone"])
        ok, why = verify_target(r["src"], r["polished"], comp, tone, expect_change=True)
        if not ok:
            reject_stats[why] += 1
            continue
        add_rec(
            build_masked_record(
                repo=r["repo"],
                src=r["src"],
                tgt=r["polished"],
                component=comp,
                tone=tone,
                reason=r["reason"],
                source_kind=r["source_kind"],
                blocked_texts=blocked_texts,
            )
        )

    # 2. Add curated guideline-compliant `minimal_pairs_v5` changes (only where natural_ko ALREADY satisfies tone+comp+L3!)
    for r in mp_rows:
        repo = r["repo"]
        if repo in excluded_repos:
            continue
        awk = r["awkward_ko"].strip()
        nat = r["natural_ko"].strip()
        comp = safe_component(r.get("component_type"))
        end = detect_ending(nat)
        if end == "haeyo":
            tone = Tone.FRIENDLY
        elif end == "hapsyo":
            tone = rng.choice([Tone.FORMAL, Tone.B2B])
        else:
            tone = rng.choice([Tone.FRIENDLY, Tone.B2B, Tone.FORMAL])
        # Never train passive formal as friendly or button as sentence
        ok, _ = verify_target(awk, nat, comp, tone, expect_change=True)
        if not ok:
            continue
        # Subsample hapsyo minimal_pairs so they don't drown out friendly RFT rewrites!
        if end == "hapsyo" and rng.random() > 0.35:
            continue
        add_rec(
            build_masked_record(
                repo=repo,
                src=awk,
                tgt=nat,
                component=comp,
                tone=tone,
                reason="부자연스러운 표현·번역투 개선",
                source_kind="verified_mp_change",
                blocked_texts=blocked_texts,
            )
        )

    # 3. Curated KEEP examples (~32% of total): Hard-Negatives + house_style that strictly pass tone/comp/L3
    target_keep = int((len(train_recs) + len(valid_recs)) * 0.45)  # ~31% of final total
    keep_pool: list[tuple[str, str, ComponentType, str]] = []
    for r in hn_rows:
        repo = r["repo"]
        if repo in excluded_repos:
            continue
        comp = safe_component(r.get("component_type"))
        for side in ("natural_a", "natural_b"):
            txt = (r.get(side) or "").strip()
            if txt:
                keep_pool.append((repo, txt, comp, "hard_neg"))
    for r in tri_rows:
        repo = r.get("repo", "")
        if not repo or repo in excluded_repos or r.get("change_type") != "house_style":
            continue
        comp = safe_component(r.get("component_type"))
        for side in ("before", "after"):
            txt = (r.get(side) or "").strip()
            if txt:
                keep_pool.append((repo, txt, comp, "house_style"))

    rng.shuffle(keep_pool)
    keep_added = 0
    for repo, txt, comp, skind in keep_pool:
        if keep_added >= target_keep:
            break
        end = detect_ending(txt)
        if end == "haeyo":
            tone = Tone.FRIENDLY
        elif end == "hapsyo":
            tone = rng.choice([Tone.FORMAL, Tone.B2B])
        else:
            tone = rng.choice([Tone.FRIENDLY, Tone.B2B, Tone.FORMAL])
        ok, _ = verify_target(txt, txt, comp, tone, expect_change=False)
        if not ok:
            continue
        rec = build_masked_record(
            repo=repo,
            src=txt,
            tgt=txt,
            component=comp,
            tone=tone,
            reason="",
            source_kind=skind,
            blocked_texts=blocked_texts,
        )
        if rec is not None:
            add_rec(rec)
            keep_added += 1

    train_samples = pack_into_chat_samples(train_recs, glossary=glossary, rng=rng)
    valid_samples = pack_into_chat_samples(valid_recs, glossary=glossary, rng=rng)

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "train.jsonl").open("w", encoding="utf-8") as fh:
        for s in train_samples:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")
    with (args.out / "valid.jsonl").open("w", encoding="utf-8") as fh:
        for s in valid_samples:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")

    summary = {
        "teacher_model": args.teacher_model,
        "rft_candidates": len(raw_cands),
        "rft_rejected": dict(reject_stats),
        "train_items": len(train_recs),
        "train_change": sum(1 for r in train_recs if r["changed"]),
        "train_keep": sum(1 for r in train_recs if not r["changed"]),
        "train_ph_items": sum(1 for r in train_recs if r["has_placeholder"]),
        "train_chat_batches": len(train_samples),
        "valid_items": len(valid_recs),
        "valid_change": sum(1 for r in valid_recs if r["changed"]),
        "valid_keep": sum(1 for r in valid_recs if not r["changed"]),
        "valid_chat_batches": len(valid_samples),
        "train_tone_counts": dict(Counter(r["tone"] for r in train_recs)),
        "source_breakdown": dict(stats),
        "excluded_repos": sorted(excluded_repos),
        "valid_repos": sorted(VALID_REPOS),
        "blocked_eval_texts_count": len(blocked_texts),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
